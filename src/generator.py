"""Answer generation module using local causal LLM (Qwen2.5) or extractive fallback."""

import logging
import os
import re
from typing import List, Dict, Any, Optional
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

logger = logging.getLogger(__name__)

# Regular expressions for cleaning answers (pre-compiled)
_FILLER_PREFIX = re.compile(
    r"^(?:"
    r"according to (?:the )?(?:document|context|text|passage|source),?\s*|"
    r"based on (?:the )?(?:document|context|text|passage|source),?\s*|"
    r"(?:the )?(?:document|context|text|passage) (?:states|says|mentions|indicates)(?: that)?\s*|"
    r"the answer is(?:\s*:)?\s*|"
    r"answer:\s*|"
    r"a:\s*"
    r")",
    re.IGNORECASE,
)

_ABSTAIN_PATTERNS = re.compile(
    r"^(?:"
    r"i (?:don'?t|do not|cannot|can'?t) (?:know|find|tell|determine|answer)|"
    r"(?:the )?(?:context|document|text|passage) (?:does not|doesn'?t) (?:contain|provide|mention|state|specify)|"
    r"(?:no|not enough) information|"
    r"cannot be (?:determined|found)|"
    r"unclear|"
    r"unknown"
    r")",
    re.IGNORECASE,
)

def postprocess_answer(raw: str) -> str:
    """Strip filler prefixes and convert LLM abstention signals to empty string."""
    ans = raw.strip()
    while True:
        new = _FILLER_PREFIX.sub("", ans, count=1).strip()
        if new == ans:
            break
        ans = new
    if not ans:
        return ""
    if _ABSTAIN_PATTERNS.match(ans):
        return ""
    return ans

class Generator:
    """Manages LLM-based answer generation and extractive fallbacks."""

    _SYSTEM_PROMPT = (
        "You are a precise question-answering assistant. "
        "Extract only the exact fact requested from the context. "
        "Answer in ONE short sentence (max 15 words). "
        "Do NOT include preambles like 'According to', 'Based on', 'The document says'. "
        "Do NOT restate the question. Do NOT explain. "
        "If the context does not contain the answer, reply with exactly: I don't know.\n\n"
        "Examples of the expected style:\n"
        "Q: Who founded the colony?\n"
        "A: Dr. Hiran Voss.\n\n"
        "Q: In what year did the Cordial Entente begin?\n"
        "A: 73 PCE.\n\n"
        "Q: What technology did Wampa Robotics produce?\n"
        "A: Industrial automation systems."
    )

    _HYDE_SYSTEM = (
        "Write a brief, plausible-sounding answer to the question in ONE sentence "
        "(max 15 words). It does not need to be true — guess if needed. "
        "No preamble, no explanation, no caveats."
    )

    def __init__(self, model_name: str, device: str = None):
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        self.model_name = model_name
        self.tokenizer = None
        self.model = None

        if os.environ.get("DISABLE_GENERATOR", "0") == "1":
            logger.warning("DISABLE_GENERATOR=1 set. Skipping LLM load. Using extractive fallback.")
            return

        local_files_only = os.environ.get("HF_HUB_OFFLINE", "0") == "1" or os.environ.get("LOCAL_FILES_ONLY", "0") == "1"

        try:
            logger.info(f"Loading answer generation model ({model_name}) on {device}...")
            self.tokenizer = AutoTokenizer.from_pretrained(
                model_name,
                padding_side="left",
                local_files_only=local_files_only,
            )
            
            if self.tokenizer.pad_token is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token

            self.model = AutoModelForCausalLM.from_pretrained(
                model_name,
                torch_dtype=torch.float16 if self.device.type == "cuda" else torch.float32,
                device_map="auto" if self.device.type == "cuda" else None,
                low_cpu_mem_usage=True,
                local_files_only=local_files_only,
                attn_implementation="sdpa",
            )
            
            if self.device.type != "cuda":
                self.model = self.model.to(self.device)
                
            self.model.eval()
            n_params = sum(p.numel() for p in self.model.parameters())
            logger.info(f"Generator model loaded successfully: {n_params:,} parameters")
        except Exception as e:
            logger.error(f"Failed to load generator model: {e}. Falling back to extractive answers.")
            self.tokenizer = None
            self.model = None

    def _stop_token_ids(self) -> List[int]:
        """IDs for ChatML <|im_end|> and standard EOS."""
        if self.tokenizer is None:
            return []
        im_end_id = self.tokenizer.convert_tokens_to_ids("<|im_end|>")
        ids = [self.tokenizer.eos_token_id]
        if im_end_id is not None and im_end_id != self.tokenizer.eos_token_id:
            ids.append(im_end_id)
        return ids

    def _build_messages(self, question: str, context_chunks: List[Dict[str, Any]], enriched_metadata: Dict[str, Any]) -> List[Dict[str, str]]:
        """Construct prompt messages incorporating situation tags from enriched metadata."""
        parts = []
        for c in context_chunks:
            doc_id = c.get("doc_id", "") or ""
            chunk_tag = ""
            if doc_id and enriched_metadata and doc_id in enriched_metadata:
                chunk_id_str = str(c.get("chunk_id", ""))
                chunk_tag = enriched_metadata[doc_id].get("chunks", {}).get(chunk_id_str, "")
                
            if chunk_tag:
                parts.append(f"[Hint: {chunk_tag}]\n{c['text']}")
            else:
                parts.append(c["text"])
                
        context = "\n\n".join(parts)

        # Trim context to avoid overflow (~500 words limit)
        max_context_words = 500
        context_words = context.split()
        if len(context_words) > max_context_words:
            context = " ".join(context_words[:max_context_words])

        return [
            {"role": "system", "content": self._SYSTEM_PROMPT},
            {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {question}"},
        ]

    def _extractive_answer(self, question: str, context_chunks: List[Dict[str, Any]]) -> str:
        """Find the sentence in context_chunks most relevant to the question."""
        if not context_chunks:
            return ""
            
        best_chunk = context_chunks[0]["text"]
        sentences = re.split(r'(?<=[.!?])\s+', best_chunk)
        question_words = set(w.lower() for w in question.split() if len(w) > 3)
        
        best_sentence = ""
        best_score = 0.0
        
        for sentence in sentences:
            sentence_lower = sentence.lower()
            score = sum(1 for w in question_words if w in sentence_lower)
            score = score / max(1, len(sentence.split()))
            
            if score > best_score:
                best_score = score
                best_sentence = sentence
                
        if best_sentence and best_score > 0:
            return best_sentence.strip()[:300]
            
        return sentences[0].strip()[:300] if sentences else best_chunk[:300]

    def generate_batch(
        self,
        questions: List[str],
        chunks_per_question: List[List[Dict[str, Any]]],
        enriched_metadata: Dict[str, Any],
        max_sub_batch: int = 16,
    ) -> List[str]:
        """Generate answers in padded batches to optimize GPU throughput."""
        if self.model is None or self.tokenizer is None:
            return [self._extractive_answer(q, c) for q, c in zip(questions, chunks_per_question)]

        answers: List[str] = ["" for _ in questions]
        items = [
            (i, self._build_messages(q, c, enriched_metadata), q, c)
            for i, (q, c) in enumerate(zip(questions, chunks_per_question))
            if c
        ]
        
        if not items:
            return answers

        stop_ids = self._stop_token_ids()
        pad_id = self.tokenizer.pad_token_id
        self.tokenizer.padding_side = "left"

        for start in range(0, len(items), max_sub_batch):
            sub = items[start:start + max_sub_batch]
            sub_messages = [it[1] for it in sub]

            sub_texts = [
                self.tokenizer.apply_chat_template(
                    m,
                    add_generation_prompt=True,
                    tokenize=False,
                )
                for m in sub_messages
            ]
            
            inputs = self.tokenizer(
                sub_texts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=8192,
            ).to(self.device)
            input_len = inputs["input_ids"].shape[1]

            with torch.no_grad():
                outputs = self.model.generate(
                    **inputs,
                    max_new_tokens=40,
                    do_sample=False,
                    use_cache=True,
                    pad_token_id=pad_id,
                    eos_token_id=stop_ids,
                )

            generated = outputs[:, input_len:]
            decoded = self.tokenizer.batch_decode(generated, skip_special_tokens=True)

            for j, (orig_i, _msgs, q, c) in enumerate(sub):
                answers[orig_i] = postprocess_answer(decoded[j])

        return answers

    def generate_hyde_pseudo_answers(self, questions: List[str], max_sub_batch: int = 8) -> List[str]:
        """Generate hypothetical answers to augment semantic search queries."""
        if self.model is None or self.tokenizer is None:
            return questions

        try:
            messages_lists = [
                [
                    {"role": "system", "content": self._HYDE_SYSTEM},
                    {"role": "user", "content": q},
                ]
                for q in questions
            ]
            texts = [
                self.tokenizer.apply_chat_template(
                    m, add_generation_prompt=True, tokenize=False
                )
                for m in messages_lists
            ]
            
            self.tokenizer.padding_side = "left"
            stop_ids = self._stop_token_ids()
            pad_id = self.tokenizer.pad_token_id

            hyde_results: List[str] = ["" for _ in questions]
            for start in range(0, len(texts), max_sub_batch):
                sub_texts = texts[start:start + max_sub_batch]
                inputs = self.tokenizer(
                    sub_texts,
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                    max_length=2048,
                ).to(self.device)
                
                input_len = inputs["input_ids"].shape[1]
                with torch.no_grad():
                    outputs = self.model.generate(
                        **inputs,
                        max_new_tokens=32,
                        do_sample=False,
                        use_cache=True,
                        pad_token_id=pad_id,
                        eos_token_id=stop_ids,
                    )
                decoded = self.tokenizer.batch_decode(outputs[:, input_len:], skip_special_tokens=True)
                for j, txt in enumerate(decoded):
                    cleaned = postprocess_answer(txt)
                    hyde_results[start + j] = cleaned or questions[start + j]

            return hyde_results
            
        except Exception as e:
            logger.warning(f"HyDE generation failed ({e}); using original queries.")
            return questions

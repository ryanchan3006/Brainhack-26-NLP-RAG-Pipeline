"""Cross-encoder reranking module using BAAI/bge-reranker-base."""

import logging
import os
from typing import List, Dict, Any, Optional
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

logger = logging.getLogger(__name__)

class Reranker:
    """Manages cross-encoder scoring of (query, document) pairs."""

    def __init__(self, model_name: str, device: str = None):
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        self.model_name = model_name
        self.tokenizer = None
        self.model = None

        # Check if we should only load locally
        local_files_only = os.environ.get("HF_HUB_OFFLINE", "0") == "1" or os.environ.get("LOCAL_FILES_ONLY", "0") == "1"

        try:
            logger.info(f"Loading cross-encoder reranker ({model_name}) on {device}...")
            self.tokenizer = AutoTokenizer.from_pretrained(
                model_name,
                local_files_only=local_files_only,
            )
            self.model = AutoModelForSequenceClassification.from_pretrained(
                model_name,
                torch_dtype=torch.float16 if self.device.type == "cuda" else torch.float32,
                local_files_only=local_files_only,
            ).to(self.device).eval()
            logger.info("Reranker loaded successfully.")
        except Exception as e:
            logger.error(f"Failed to load reranker: {e}. Hybrid retrieval will skip reranking.")
            self.tokenizer = None
            self.model = None

    def rerank(self, question: str, candidates: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Rerank a list of candidates based on cross-encoder similarity scores.

        Each candidate dict must contain a 'text' key.
        Appends 'rerank_score' to candidate dicts and returns candidates sorted descending by score.
        """
        if not candidates or self.model is None or self.tokenizer is None:
            return candidates

        pairs = [(question, c["text"]) for c in candidates]
        try:
            with torch.no_grad():
                inputs = self.tokenizer(
                    pairs,
                    padding=True,
                    truncation=True,
                    max_length=512,
                    return_tensors="pt",
                ).to(self.device)
                
                logits = self.model(**inputs).logits.view(-1)
                scores = logits.float().cpu().numpy()
                
            for c, s in zip(candidates, scores):
                c["rerank_score"] = float(s)
                
            return sorted(candidates, key=lambda c: c.get("rerank_score", 0.0), reverse=True)
            
        except Exception as e:
            logger.warning(f"Reranking execution failed ({e}); falling back to original order.")
            return candidates

"""Reciprocal Rank Fusion (RRF) and focused answer building logic."""

import logging
import re
from typing import List, Dict, Any, Tuple, Set
import numpy as np
from bm25_search import bm25_tokenize

logger = logging.getLogger(__name__)

def extract_best_sentence(question: str, chunk_text: str) -> str:
    """Pick the sentence within chunk_text most relevant to the question based on token overlap."""
    text = (chunk_text or "").strip()
    if not text:
        return ""
    sentences = re.split(r"(?<=[.!?])\s+", text)
    if len(sentences) <= 1:
        return text
        
    q_tokens = set(bm25_tokenize(question))
    if not q_tokens:
        return sentences[0].strip()
        
    best_sentence = sentences[0]
    best_score = -1
    for sentence in sentences:
        s = sentence.strip()
        if not s:
            continue
        s_tokens = set(bm25_tokenize(s))
        overlap = len(q_tokens & s_tokens)
        if overlap > best_score:
            best_score = overlap
            best_sentence = s
    return best_sentence.strip()

def build_focused_answer(question: str, chunks: List[Dict[str, Any]]) -> str:
    """Prepend the best matching sentence for each chunk before its full text.

    This ensures the most relevant sentence sits at the top of the context window
    while preserving the rest of the chunk for recall safety.
    """
    parts: List[str] = []
    for c in chunks:
        text = (c.get("text") or "").strip()
        if not text:
            continue
        best = extract_best_sentence(question, text)
        if best and best != text:
            parts.append(best + " " + text)
        else:
            parts.append(text)
    return "\n\n".join(parts)

def get_top_unique_doc_ids(chunks: List[Dict[str, Any]], n: int = 3) -> List[str]:
    """Retrieve top-n distinct doc_ids from the retrieval ranking."""
    seen: Set[str] = set()
    out: List[str] = []
    for c in chunks:
        d = c.get("doc_id")
        if d and d not in seen:
            seen.add(d)
            out.append(d)
        if len(out) >= n:
            break
    return out

def build_dump_answer(chunks: List[Dict[str, Any]]) -> str:
    """Concatenate the text of the given chunks with double newlines."""
    parts = []
    for c in chunks:
        text = (c.get("text") or "").strip()
        if text:
            parts.append(text)
    return "\n\n".join(parts)

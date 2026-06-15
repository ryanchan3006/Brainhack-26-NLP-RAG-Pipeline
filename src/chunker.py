"""Document chunking utilities."""

import re
from typing import Any, Union, Dict, List, Tuple

def normalize_document(doc: Any, fallback_idx: int) -> Tuple[str, str]:
    """Extract (doc_id, text) from a harness document.

    Accepts the common key variants and falls back to a synthetic id if none is provided.
    """
    if isinstance(doc, dict):
        doc_id = (
            doc.get("id")
            or doc.get("doc_id")
            or doc.get("document_id")
            or f"DOC-{fallback_idx + 1:04d}"
        )
        text = (
            doc.get("text")
            or doc.get("document")
            or doc.get("content")
            or doc.get("body")
            or ""
        )
        return str(doc_id), str(text)
    # Backwards-compatibility: harness used to send raw strings
    return f"DOC-{fallback_idx + 1:04d}", str(doc)

def chunk_document(
    text: str,
    doc_id: str,
    chunk_size: int = 400,
    overlap: int = 100,
) -> List[Dict[str, Any]]:
    """Split a single document into overlapping chunks of roughly `chunk_size` words.

    Matches the logic in train.py exactly. Each chunk dict contains:
    - 'text': str
    - 'doc_id': str
    - 'chunk_id': int (0-indexed per document)
    """
    paragraphs = re.split(r'\n\s*\n', text.strip())
    chunks: List[Dict[str, Any]] = []
    current_chunk_words: List[str] = []
    current_chunk_word_count = 0

    for para in paragraphs:
        para = para.strip()
        if not para:
            continue
        para_words = para.split()

        # If this paragraph alone exceeds chunk_size, we need to split it
        if len(para_words) >= chunk_size:
            # First, flush whatever we have in current_chunk
            if current_chunk_words:
                chunks.append({
                    'text': ' '.join(current_chunk_words),
                    'doc_id': doc_id,
                    'chunk_id': len(chunks)
                })
                current_chunk_words = []
                current_chunk_word_count = 0

            # Split the long paragraph into chunk_size pieces with overlap
            for i in range(0, len(para_words), chunk_size - overlap):
                chunk_words = para_words[i:i + chunk_size]
                if len(chunk_words) < 20:  # Skip tiny leftover chunks
                    continue
                chunks.append({
                    'text': ' '.join(chunk_words),
                    'doc_id': doc_id,
                    'chunk_id': len(chunks)
                })
        else:
            # Normal case: add paragraph to current chunk
            if current_chunk_word_count + len(para_words) > chunk_size and current_chunk_words:
                chunks.append({
                    'text': ' '.join(current_chunk_words),
                    'doc_id': doc_id,
                    'chunk_id': len(chunks)
                })
                overlap_words = current_chunk_words[-overlap:] if len(current_chunk_words) > overlap else current_chunk_words
                current_chunk_words = overlap_words + para_words
                current_chunk_word_count = len(current_chunk_words)
            else:
                current_chunk_words.extend(para_words)
                current_chunk_word_count += len(para_words)

    if current_chunk_words:
        chunks.append({
            'text': ' '.join(current_chunk_words),
            'doc_id': doc_id,
            'chunk_id': len(chunks)
        })

    return chunks

def chunk_documents(
    documents: List[Any],
    chunk_size: int = 400,
    overlap: int = 100,
) -> List[Dict[str, Any]]:
    """Chunk a list of documents.

    Maintains per-document 0-indexed chunk_id.
    """
    all_chunks: List[Dict[str, Any]] = []
    for doc_idx, doc in enumerate(documents):
        doc_id, doc_text = normalize_document(doc, doc_idx)
        if doc_text:
            doc_chunks = chunk_document(doc_text, doc_id, chunk_size, overlap)
            all_chunks.extend(doc_chunks)
    return all_chunks

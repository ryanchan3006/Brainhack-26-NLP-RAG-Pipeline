"""Synthetic question indexing, search, and shortcut logic."""

import logging
from typing import List, Dict, Any, Tuple, Optional, Set
import numpy as np
import faiss

logger = logging.getLogger(__name__)

class SyntheticQuestionSearcher:
    """Manages index of synthetic questions to accelerate QA using cached answers."""

    def __init__(self):
        self.sq_index: Optional[faiss.Index] = None
        self.sq_chunk_idx: List[int] = []
        self.sq_answer: List[str] = []
        self.chunks: List[Dict[str, Any]] = []

    def build(self, chunks: List[Dict[str, Any]], enriched_metadata: Dict[str, Any], embedder: Any) -> None:
        """Build a parallel FAISS index over Gemini-generated synthetic questions."""
        self.chunks = chunks
        if not chunks or not enriched_metadata:
            logger.info("No chunks or enrichment; skipping synthetic-question index")
            return

        question_texts: List[str] = []
        chunk_indices: List[int] = []
        answers: List[str] = []

        for chunk_idx, c in enumerate(chunks):
            doc_id = c.get("doc_id", "") or ""
            meta = enriched_metadata.get(doc_id)
            if not meta:
                continue
            
            chunk_id_str = str(c.get("chunk_id", ""))
            qa_list = meta.get("chunk_qa", {}).get(chunk_id_str, [])
            for qa in qa_list or []:
                if not isinstance(qa, dict):
                    continue
                q = qa.get("q", "")
                a = qa.get("a", "")
                if q:
                    question_texts.append(q)
                    chunk_indices.append(chunk_idx)
                    answers.append(str(a) if a else "")

        if not question_texts:
            logger.info("No synthetic questions found in enrichment; SQ index disabled")
            return

        logger.info(f"Embedding {len(question_texts)} synthetic questions...")
        sq_embeddings = embedder.encode_queries(question_texts)
        
        self.sq_index = faiss.IndexFlatIP(sq_embeddings.shape[1])
        self.sq_index.add(sq_embeddings)
        self.sq_chunk_idx = chunk_indices
        self.sq_answer = answers

        n_with_answer = sum(1 for a in answers if a)
        logger.info(
            f"Built synthetic-question FAISS index: {len(question_texts)} questions across "
            f"{len(set(chunk_indices))} chunks — {n_with_answer} have stored answers for shortcut"
        )

    def search(self, query_embeddings: np.ndarray, k: int) -> Tuple[np.ndarray, np.ndarray]:
        """Search the synthetic question index.

        Returns:
            scores: shape (n_queries, k)
            indices: shape (n_queries, k)
        """
        if self.sq_index is None or not self.sq_chunk_idx:
            n_queries = query_embeddings.shape[0]
            return np.zeros((n_queries, k), dtype=np.float32), -np.ones((n_queries, k), dtype=np.int64)
            
        return self.sq_index.search(query_embeddings, k)

    def try_shortcut(
        self,
        questions: List[str],
        q_embs: np.ndarray,
        harness_doc_ids: Set[str],
        threshold: float = 0.99,
        top_k_for_docs: int = 10,
    ) -> List[Optional[Dict[str, Any]]]:
        """Check if any query is a paraphrase of a synthetic question to skip full retrieval."""
        if (
            self.sq_index is None
            or not self.sq_chunk_idx
            or not self.sq_answer
            or len(questions) == 0
        ):
            return [None] * len(questions)

        # Batch search all query embeddings
        sq_scores_arr, sq_indices_arr = self.sq_index.search(q_embs, top_k_for_docs)
        
        from generator import postprocess_answer

        out: List[Optional[Dict[str, Any]]] = []
        for q_i in range(len(questions)):
            top_score = float(sq_scores_arr[q_i, 0])
            if top_score < threshold:
                out.append(None)
                continue

            top_sq_idx = int(sq_indices_arr[q_i, 0])
            if not (0 <= top_sq_idx < len(self.sq_answer)):
                out.append(None)
                continue

            stored_answer = self.sq_answer[top_sq_idx]
            if not stored_answer:
                out.append(None)
                continue

            cleaned = postprocess_answer(stored_answer)
            if not cleaned:
                out.append(None)
                continue

            # Build top-3 unique doc_ids from the hits
            seen_docs: Set[str] = set()
            top_docs: List[str] = []
            for k in range(top_k_for_docs):
                sq_i = int(sq_indices_arr[q_i, k])
                if not (0 <= sq_i < len(self.sq_chunk_idx)):
                    continue
                ci = self.sq_chunk_idx[sq_i]
                if not (0 <= ci < len(self.chunks)):
                    continue
                did = self.chunks[ci].get("doc_id", "")
                if not did or did in seen_docs:
                    continue
                if harness_doc_ids and did not in harness_doc_ids:
                    continue
                seen_docs.add(did)
                top_docs.append(did)
                if len(top_docs) >= 3:
                    break

            if not top_docs:
                out.append(None)
                continue

            out.append({"documents": top_docs, "answer": cleaned})

        return out

    def get_top_chunks_from_sq(self, sq_indices_row: np.ndarray, harness_doc_ids: Set[str], limit: int) -> List[Dict[str, Any]]:
        """Map top synthetic question hits back to their source chunks, filtering by harness docs."""
        out: List[Dict[str, Any]] = []
        seen_chunks: Set[int] = set()
        for k in range(sq_indices_row.shape[0]):
            sq_idx = int(sq_indices_row[k])
            if sq_idx < 0 or sq_idx >= len(self.sq_chunk_idx):
                continue
            chunk_idx = self.sq_chunk_idx[sq_idx]
            if chunk_idx in seen_chunks:
                continue
            if not (0 <= chunk_idx < len(self.chunks)):
                continue
            chunk = self.chunks[chunk_idx]
            if harness_doc_ids and chunk.get("doc_id") not in harness_doc_ids:
                continue
            seen_chunks.add(chunk_idx)
            out.append(chunk)
            if len(out) >= limit:
                break
        return out

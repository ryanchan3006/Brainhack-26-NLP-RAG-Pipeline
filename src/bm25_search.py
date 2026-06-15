"""BM25 sparse searcher with scipy matrix acceleration."""

import logging
import re
from collections import Counter
from typing import List, Dict, Any, Optional
import numpy as np

logger = logging.getLogger(__name__)

def bm25_tokenize(text: str) -> List[str]:
    """Tokenize for BM25: lowercase + split on non-alphanumeric.

    Aggressive splitting (e.g. 'DOC-505' -> ['doc', '505']) so that a
    query like '505' or 'doc-505' both produce hits.
    """
    return [t for t in re.split(r"[^a-z0-9]+", text.lower()) if t]

class BM25Searcher:
    """Manages standard BM25 retrieval and optimized sparse batch retrieval."""

    def __init__(self):
        self.bm25: Optional[Any] = None
        self._bm25_matrix: Optional[Any] = None
        self._bm25_vocab: Dict[str, int] = {}

    def build(self, chunks: List[Dict[str, Any]], enriched_metadata: Dict[str, Any]) -> None:
        """Build the BM25 index over chunk text, doc IDs, and Gemini metadata (entities/tags/QA)."""
        if not chunks:
            logger.warning("No chunks available, skipping BM25 index build")
            return

        try:
            from rank_bm25 import BM25Okapi
        except ImportError:
            logger.error("rank_bm25 not installed; hybrid search disabled.")
            return

        tokenized_corpus: List[List[str]] = []
        for c in chunks:
            doc_id = c.get("doc_id", "") or ""
            text = c.get("text", "") or ""
            parts = [text, doc_id]

            meta = enriched_metadata.get(doc_id) if enriched_metadata else None
            if meta:
                parts.append(" ".join(meta.get("entities", []) or []))
                parts.append(" ".join(meta.get("tags", []) or []))
                chunk_id_str = str(c.get("chunk_id", ""))
                chunk_tag = meta.get("chunks", {}).get(chunk_id_str, "")
                if chunk_tag:
                    parts.append(chunk_tag)
                # Synthetic Q/A: index BOTH the question text and the answer
                for qa in meta.get("chunk_qa", {}).get(chunk_id_str, []) or []:
                    if isinstance(qa, dict):
                        if qa.get("q"):
                            parts.append(qa["q"])
                        if qa.get("a"):
                            parts.append(qa["a"])

            tokenized_corpus.append(bm25_tokenize(" ".join(parts)))

        self.bm25 = BM25Okapi(tokenized_corpus)
        logger.info(f"Built rank_bm25 index over {len(tokenized_corpus)} chunks")

        # Build scipy-sparse accelerated matrix
        self._build_sparse_matrix(tokenized_corpus)

    def _build_sparse_matrix(self, tokenized_corpus: List[List[str]]) -> None:
        """Build SciPy CSR matrix of pre-weighted BM25 contributions.

        Enables fast O(Q @ M.T) scoring of queries.
        k1=1.5, b=0.75 match rank_bm25.
        """
        try:
            from scipy.sparse import csr_matrix
        except ImportError:
            logger.warning("scipy unavailable; staying on rank_bm25 (per-query) path.")
            self._bm25_matrix = None
            return

        n_docs = len(tokenized_corpus)
        if n_docs == 0:
            return

        vocab: Dict[str, int] = {}
        doc_lens = np.zeros(n_docs, dtype=np.float32)
        for d, toks in enumerate(tokenized_corpus):
            doc_lens[d] = len(toks)
            for tok in toks:
                if tok not in vocab:
                    vocab[tok] = len(vocab)

        n_vocab = len(vocab)
        if n_vocab == 0:
            self._bm25_matrix = None
            return

        avgdl = float(doc_lens.mean()) if n_docs > 0 else 1.0

        rows: List[int] = []
        cols: List[int] = []
        tfs: List[float] = []
        doc_freq = np.zeros(n_vocab, dtype=np.float32)
        
        for d, toks in enumerate(tokenized_corpus):
            if not toks:
                continue
            for tok, cnt in Counter(toks).items():
                t = vocab[tok]
                rows.append(d)
                cols.append(t)
                tfs.append(cnt)
                doc_freq[t] += 1.0

        rows_arr = np.asarray(rows, dtype=np.int32)
        cols_arr = np.asarray(cols, dtype=np.int32)
        tf_arr = np.asarray(tfs, dtype=np.float32)

        k1, b = 1.5, 0.75
        idf = np.log(1.0 + (n_docs - doc_freq + 0.5) / (doc_freq + 0.5)).astype(np.float32)

        doc_len_norm = 1.0 - b + b * doc_lens / max(avgdl, 1e-9)
        denom = tf_arr + k1 * doc_len_norm[rows_arr]
        weighted = idf[cols_arr] * tf_arr * (k1 + 1.0) / denom

        self._bm25_matrix = csr_matrix(
            (weighted, (rows_arr, cols_arr)),
            shape=(n_docs, n_vocab),
            dtype=np.float32,
        )
        self._bm25_vocab = vocab
        logger.info(
            f"Built scipy-sparse BM25 matrix: {n_docs} chunks x {n_vocab} vocab, "
            f"{self._bm25_matrix.nnz:,} non-zeros"
        )

    def get_scores(self, query: str) -> np.ndarray:
        """Get BM25 scores for a single query across all documents."""
        if self.bm25 is None:
            return np.array([])
        tokens = bm25_tokenize(query)
        if not tokens:
            return np.zeros(self.bm25.corpus_size, dtype=np.float32)
        return np.asarray(self.bm25.get_scores(tokens), dtype=np.float32)

    def get_scores_batch(self, queries: List[str]) -> Optional[np.ndarray]:
        """Compute BM25 scores for a batch of queries.

        Returns (n_queries, n_chunks) float32 array, or None if scipy is not available.
        """
        if self._bm25_matrix is None or not self._bm25_vocab:
            return None

        from scipy.sparse import csr_matrix

        tokenized_queries = [bm25_tokenize(q) for q in queries]
        n_queries = len(tokenized_queries)
        n_docs, n_vocab = self._bm25_matrix.shape

        q_rows: List[int] = []
        q_cols: List[int] = []
        q_vals: List[float] = []
        
        for q, toks in enumerate(tokenized_queries):
            for tok, cnt in Counter(toks).items():
                t = self._bm25_vocab.get(tok)
                if t is None:
                    continue
                q_rows.append(q)
                q_cols.append(t)
                q_vals.append(float(cnt))

        if not q_rows:
            return np.zeros((n_queries, n_docs), dtype=np.float32)

        Q = csr_matrix(
            (
                np.asarray(q_vals, dtype=np.float32),
                (
                    np.asarray(q_rows, dtype=np.int32),
                    np.asarray(q_cols, dtype=np.int32),
                ),
            ),
            shape=(n_queries, n_vocab),
            dtype=np.float32,
        )
        return (Q @ self._bm25_matrix.T).toarray()

"""FAISS dense searcher for document chunk retrieval."""

import logging
from pathlib import Path
from typing import Tuple, Optional, List, Dict, Any
import numpy as np
import faiss
from embedder import Embedder
from enrichment import build_enriched_chunk_text

logger = logging.getLogger(__name__)

class DenseSearcher:
    """Manages the FAISS index for dense semantic retrieval."""

    def __init__(self, faiss_path: Optional[Path] = None):
        self.faiss_path = faiss_path
        self.index: Optional[faiss.Index] = None
        
        if self.faiss_path and self.faiss_path.exists():
            try:
                self.index = faiss.read_index(str(self.faiss_path))
                logger.info(f"Loaded FAISS index from {self.faiss_path} with {self.index.ntotal} vectors")
            except Exception as e:
                logger.error(f"Failed to load FAISS index from {self.faiss_path}: {e}")
        else:
            if self.faiss_path:
                logger.warning(f"FAISS index not found at {self.faiss_path}")

    @property
    def ntotal(self) -> int:
        """Return the number of vectors in the index."""
        return self.index.ntotal if self.index is not None else 0

    @property
    def dimension(self) -> int:
        """Return the vector dimension of the index."""
        return self.index.d if self.index is not None else 0

    def rebuild_from_chunks(
        self,
        chunks: List[Dict[str, Any]],
        enriched_metadata: Dict[str, Any],
        embedder: Embedder,
        batch_size: int = 64,
    ) -> None:
        """Re-embed all chunks using the current embedder and build a new FlatIP index.

        Uses enriched chunk texts (summary + entities + chunk tag) so that
        embeddings capture additional metadata signal.
        """
        logger.info(f"Rebuilding main FAISS index from {len(chunks)} chunks...")
        texts = [
            build_enriched_chunk_text(c, enriched_metadata)
            for c in chunks
        ]
        
        embeddings = embedder.encode_documents(texts, batch_size=batch_size)
        dimension = embeddings.shape[1]
        
        new_index = faiss.IndexFlatIP(dimension)
        new_index.add(embeddings)
        self.index = new_index
        logger.info(f"Built FAISS index with {new_index.ntotal} vectors, dim={dimension}")

    def augment_index(self, embeddings: np.ndarray) -> None:
        """Append new normalized embeddings directly to the in-memory index."""
        if self.index is None:
            dimension = embeddings.shape[1]
            self.index = faiss.IndexFlatIP(dimension)
            
        # Ensure embeddings are normalized and float32
        embeddings_f32 = embeddings.astype("float32")
        faiss.normalize_L2(embeddings_f32)
        self.index.add(embeddings_f32)
        logger.info(f"Augmented FAISS index. Total vectors: {self.index.ntotal}")

    def search(self, query_embeddings: np.ndarray, k: int) -> Tuple[np.ndarray, np.ndarray]:
        """Search the FAISS index for the top-k nearest neighbors.

        Query embeddings should be pre-normalized.
        Returns:
            scores: float array of shape (n_queries, k)
            indices: int array of shape (n_queries, k)
        """
        if self.index is None or self.index.ntotal == 0:
            n_queries = query_embeddings.shape[0]
            # Return empty results
            return np.zeros((n_queries, k), dtype=np.float32), -np.ones((n_queries, k), dtype=np.int64)
            
        return self.index.search(query_embeddings, k)

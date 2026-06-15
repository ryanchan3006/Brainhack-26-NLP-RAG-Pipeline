"""Embedding model wrapper using SentenceTransformers."""

import logging
import numpy as np
import torch
from sentence_transformers import SentenceTransformer

logger = logging.getLogger(__name__)

class Embedder:
    """Wrapper for dense embedding models."""

    def __init__(self, model_name: str, device: str = None):
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = str(device)
        self.model_name = model_name
        
        logger.info(f"Loading embedding model ({model_name}) on {self.device}...")
        self.model = SentenceTransformer(
            model_name,
            device=self.device,
        )
        logger.info(f"Embedding model loaded on {self.device}")

    def encode_queries(self, queries: list[str], batch_size: int = 32) -> np.ndarray:
        """Encode queries using the recommended query prefix prompt.

        Returns L2-normalized numpy array.
        """
        import faiss
        embs = self.model.encode(
            queries,
            batch_size=batch_size,
            convert_to_numpy=True,
            prompt_name="query",
            show_progress_bar=False,
        )
        embs = embs.astype("float32")
        faiss.normalize_L2(embs)
        return embs

    def encode_documents(self, texts: list[str], batch_size: int = 64) -> np.ndarray:
        """Encode documents/chunks without query prefix.

        Returns L2-normalized numpy array.
        """
        import faiss
        embs = self.model.encode(
            texts,
            batch_size=batch_size,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        embs = embs.astype("float32")
        faiss.normalize_L2(embs)
        return embs

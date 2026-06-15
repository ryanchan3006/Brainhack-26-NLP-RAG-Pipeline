"""Central configuration for the modular local RAG QA pipeline."""

import os
from pathlib import Path

# Base Directories
SRC_DIR = Path(__file__).resolve().parent
REPO_ROOT = SRC_DIR.parent

# Data Paths
DATA_DIR = REPO_ROOT / "data"
# Support fallback / override
if not DATA_DIR.exists():
    DATA_DIR = Path("/workspace/data")

FAISS_PATH = DATA_DIR / "faiss_index.bin"
METADATA_PATH = DATA_DIR / "chunks_metadata.pkl"
ENRICHED_PATH = DATA_DIR / "enriched_metadata.json"
CANONICAL_PATH = DATA_DIR / "canonical_entities.json"

# Models
EMBEDDING_MODEL = "mongodb/mdbr-leaf-ir"
GENERATOR_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
RERANKER_MODEL = "BAAI/bge-reranker-base"

# Document processing parameters
CHUNK_SIZE = 400
CHUNK_OVERLAP = 100

# Retrieval & Fusion Parameters
ANSWER_TOP_K = 2
DOC_TOP_K = 3
RETRIEVAL_POOL_SIZE = 60
RRF_K = 30
SQ_SHORTCUT_THRESHOLD = 0.99
USE_BM25 = True

# Device settings
FORCE_DEVICE = os.environ.get("FORCE_DEVICE")  # optional: e.g. "cpu", "cuda"

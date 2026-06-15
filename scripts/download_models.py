"""
Download models during Docker build so they're cached locally.
The container won't have internet access during evaluation.

This just loads the models to download them into the HuggingFace cache
(/workspace/.cache/huggingface/), which persists in the Docker image.
At runtime, models are loaded from cache using local_files_only=True.
"""
import os
os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "1"

print("=" * 60)
print("Downloading embedding model: mongodb/mdbr-leaf-ir...")
print("=" * 60)
from sentence_transformers import SentenceTransformer
_ = SentenceTransformer("mongodb/mdbr-leaf-ir")
print("✅ Embedding model downloaded to HF cache!")

print("=" * 60)
print("Downloading cross-encoder reranker: BAAI/bge-reranker-base...")
print("=" * 60)
from huggingface_hub import snapshot_download
# Reranks top-N hybrid retrieval candidates → top-K before LLM generation.
# Significantly improves doc retrieval precision (the binary cliff in
# the new scoring system).
snapshot_download(repo_id="BAAI/bge-reranker-base")
print("✅ Reranker downloaded to HF cache!")

print("=" * 60)
print("Downloading generation model: Qwen/Qwen2.5-1.5B-Instruct...")
print("=" * 60)
# Qwen2.5-1.5B-Instruct: ~1.54B params. Smaller than 3B = ~2-3× faster
# inference. Quality trade-off is acceptable because our pipeline now
# routes high-confidence factoid queries to the SQ shortcut (using
# Gemini's pre-computed answers, no LLM call). The LLM only handles
# harder synthesis/extraction cases where 1.5B is still capable.
snapshot_download(repo_id="Qwen/Qwen2.5-1.5B-Instruct")
print("✅ Generation model downloaded to HF cache!")

print("=" * 60)
print("All models downloaded and cached successfully!")
cache_dir = "/workspace/.cache/huggingface"
if os.path.exists(cache_dir):
    total_size = sum(
        sum(os.path.getsize(os.path.join(dirpath, f)) for f in filenames)
        for dirpath, _, filenames in os.walk(cache_dir)
    ) / (1024**3)
    print(f"Total cache size: {total_size:.2f} GB")
print("=" * 60)

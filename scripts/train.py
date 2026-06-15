"""
Training script for the NLP RAG pipeline.

This script:
1. Loads all documents from the documents/ folder
2. Chunks them into searchable pieces
3. Creates embeddings for each chunk
4. Builds a FAISS index for fast searching
5. Saves everything so nlp_manager.py can load it quickly

Run this on your GCP workbench.

Usage:
    python nlp/src/train.py                         # looks for documents in ../documents/
    python nlp/src/train.py /path/to/documents       # or pass the path directly
"""

import json
import os
import pickle
import re
import sys
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer
import torch


def chunk_document(text: str, doc_id: str, chunk_size: int = 400, overlap: int = 100) -> list[dict]:
    """
    Split a document into overlapping chunks of roughly `chunk_size` words.
    
    Args:
        text: The full document text
        doc_id: The document ID (e.g., "DOC-0001")
        chunk_size: Target number of words per chunk
        overlap: Number of words of overlap between consecutive chunks
    
    Returns:
        List of dicts with 'text', 'doc_id', and 'chunk_id'
    """
    # Split into paragraphs first
    paragraphs = re.split(r'\n\s*\n', text.strip())
    
    chunks = []
    current_chunk_words = []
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
                # Save current chunk and start a new one with overlap
                chunks.append({
                    'text': ' '.join(current_chunk_words),
                    'doc_id': doc_id,
                    'chunk_id': len(chunks)
                })
                # Keep last `overlap` words from previous chunk for continuity
                overlap_words = current_chunk_words[-overlap:] if len(current_chunk_words) > overlap else current_chunk_words
                current_chunk_words = overlap_words + para_words
                current_chunk_word_count = len(current_chunk_words)
            else:
                current_chunk_words.extend(para_words)
                current_chunk_word_count += len(para_words)
    
    # Flush remaining
    if current_chunk_words:
        chunks.append({
            'text': ' '.join(current_chunk_words),
            'doc_id': doc_id,
            'chunk_id': len(chunks)
        })
    
    return chunks


def apply_sliding_window(chunks: list[dict], window_size: int = 2, step: int = 1) -> list[dict]:
    """
    Slide a window of `window_size` adjacent same-doc chunks, advancing by `step`.
    Each output chunk concatenates the text of its source chunks and records
    their original IDs in `source_chunk_ids` (used for enrichment tag lookup).
    """
    if window_size <= 1:
        return chunks

    doc_order = []
    doc_groups: dict[str, list[dict]] = {}
    for chunk in chunks:
        doc_id = chunk["doc_id"]
        if doc_id not in doc_groups:
            doc_order.append(doc_id)
            doc_groups[doc_id] = []
        doc_groups[doc_id].append(chunk)

    windowed: list[dict] = []
    for doc_id in doc_order:
        doc_chunk_list = doc_groups[doc_id]
        n = len(doc_chunk_list)
        num_windows = max(1, n - window_size + 1)
        for i in range(0, num_windows, step):
            window = doc_chunk_list[i : i + window_size]
            windowed.append({
                "text": " ".join(c["text"] for c in window),
                "doc_id": doc_id,
                "chunk_id": len(windowed),
                "source_chunk_ids": [c["chunk_id"] for c in window],
            })

    return windowed


def find_documents_dir() -> Path:
    """Find the documents directory. Tries several common locations."""
    # Try command-line argument
    if len(sys.argv) > 1:
        path = Path(sys.argv[1])
        if path.exists():
            return path
    
    # Try relative to repo (til-26/../documents/)
    script_dir = Path(__file__).resolve().parent  # til-26/nlp/src/
    repo_root = script_dir.parent.parent  # til-26/
    
    candidates = [
        repo_root.parent / "documents",          # ../documents/
        repo_root / ".." / "documents",           # same
        repo_root.parent / "data" / "documents",  # ../data/documents/
        Path.home() / "novice" / "nlp" / "documents",  # /home/jupyter/novice/nlp/documents/
        Path.home() / "advanced" / "nlp" / "documents",
        Path("/home/jupyter/novice/nlp/documents"),
        Path("/home/jupyter/advanced/nlp/documents"),
        Path(".") / "documents",                  # ./documents/
    ]
    
    for path in candidates:
        resolved = path.resolve()
        if resolved.exists() and any(resolved.glob("*.txt")):
            return resolved
    
    # If nothing found, prompt user
    print(f"ERROR: Could not find documents directory!")
    print(f"Please provide the path to the documents folder as an argument:")
    print(f"  python {sys.argv[0]} /path/to/documents/")
    sys.exit(1)


def main():
    # Find documents directory
    documents_dir = find_documents_dir()
    print(f"Documents directory: {documents_dir}")
    
    # Output directory - save data next to the repo (or current directory)
    output_dir = Path.cwd() / "data"
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"Output directory: {output_dir}")
    
    # ==========================================
    # Step 1a: Load enriched metadata (if available)
    # ==========================================
    enriched_metadata = {}
    enriched_path = output_dir / "enriched_metadata.json"
    if enriched_path.exists():
        with open(enriched_path, "r") as f:
            enriched_metadata = json.load(f)
        print(f"\n✅ Loaded enriched metadata for {len(enriched_metadata)} documents (from Gemini)")
    else:
        print(f"\nℹ️  No enriched_metadata.json found. Run enrich_documents.py first for better search quality.")
    
    # ==========================================
    # Step 1b: Load and chunk all documents
    # ==========================================
    print("\n" + "=" * 60)
    print("STEP 1: Loading and chunking documents...")
    print("=" * 60)
    
    all_chunks = []
    doc_files = sorted(documents_dir.glob("*.txt"))
    
    for doc_file in doc_files:
        doc_id = doc_file.stem  # e.g., "DOC-0001"
        with open(doc_file, "r", encoding="utf-8") as f:
            text = f.read()
        
        chunks = chunk_document(text, doc_id)
        all_chunks.extend(chunks)
    
    if len(all_chunks) == 0:
        print(f"ERROR: No chunks created! Check that documents exist in {documents_dir}")
        print(f"Files found: {len(doc_files)}")
        sys.exit(1)

    raw_chunk_count = len(all_chunks)
    all_chunks = apply_sliding_window(all_chunks, window_size=2, step=1)

    print(f"  Loaded {len(doc_files)} documents")
    print(f"  Created {raw_chunk_count} semantic chunks → {len(all_chunks)} after sliding window (size=2, step=1)")
    print(f"  Avg chunk length: {sum(len(c['text'].split()) for c in all_chunks) // len(all_chunks)} words")
    
    # ==========================================
    # Step 2: Create embeddings (with enriched metadata if available)
    # ==========================================
    print("\n" + "=" * 60)
    print("STEP 2: Creating embeddings with mongodb/mdbr-leaf-ir...")
    print("=" * 60)
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"  Using device: {device}")
    
    # mdbr-leaf-ir: 23M params, #1 BEIR retrieval among <=100M-param
    # models. Smaller and stronger than Granite small EN R2. Symmetric
    # encoding (same forward for queries and docs).
    embedder = SentenceTransformer("mongodb/mdbr-leaf-ir", device=device)
    
    # Build text for embedding — prepend Gemini-generated enrichment
    # (doc summary, entities, chunk-level tag) to each chunk before
    # encoding. The dense vector then captures topical signal beyond the
    # raw chunk prose. Prefix is capped at ~40 words so the chunk's own
    # content still dominates. Chunks without enrichment encode raw text.
    # IMPORTANT: nlp_manager.py uses the same wrapping in
    # _build_enriched_chunk_text so train-time and runtime stay aligned.
    def _build_enriched_text(chunk: dict, max_prefix_words: int = 40) -> str:
        text = chunk.get("text", "") or ""
        meta = enriched_metadata.get(chunk.get("doc_id", ""))
        if not meta:
            return text
        parts: list[str] = []
        summary = (meta.get("summary") or "").strip()
        if summary:
            parts.append(summary)
        entities = meta.get("entities") or []
        if entities:
            parts.append("Entities: " + ", ".join(str(e) for e in entities[:10]))
        source_ids = chunk.get("source_chunk_ids") or [chunk.get("chunk_id", "")]
        chunk_tag = " | ".join(
            t for sid in source_ids
            if (t := (meta.get("chunks", {}).get(str(sid), "") or "").strip())
        )
        if chunk_tag:
            parts.append(chunk_tag)
        if not parts:
            return text
        prefix = " | ".join(parts)
        prefix_words = prefix.split()
        if len(prefix_words) > max_prefix_words:
            prefix = " ".join(prefix_words[:max_prefix_words])
        return prefix + "\n\n" + text

    chunk_texts = [_build_enriched_text(c) for c in all_chunks]

    enriched_count = sum(1 for c in all_chunks if c["doc_id"] in enriched_metadata)
    if enriched_count > 0:
        print(f"  ✅ Encoded with enrichment prefix for {enriched_count}/{len(chunk_texts)} chunks")
    else:
        print(f"  No enriched metadata found — encoding raw chunk text.")
    
    # Encode in batches to avoid memory issues
    batch_size = 256
    all_embeddings = []
    
    for i in range(0, len(chunk_texts), batch_size):
        batch = chunk_texts[i:i + batch_size]
        # Granite Embedding R2: no task/prompt_name routing. Plain text in,
        # symmetric query/doc encoding (same forward path for both at
        # retrieval time in nlp_manager.py).
        embeddings = embedder.encode(
            batch,
            show_progress_bar=True,
            convert_to_numpy=True,
        )
        all_embeddings.append(embeddings)
        print(f"  Embedded chunks {i} to {min(i + batch_size, len(chunk_texts))} / {len(chunk_texts)}")
    
    embeddings = np.vstack(all_embeddings)
    print(f"  Embedding shape: {embeddings.shape}")
    print(f"  Embedding dimension: {embeddings.shape[1]}")
    
    # ==========================================
    # Step 3: Build FAISS index
    # ==========================================
    print("\n" + "=" * 60)
    print("STEP 3: Building FAISS index...")
    print("=" * 60)
    
    try:
        import faiss
    except ImportError:
        print("faiss not installed. Installing faiss-cpu...")
        import subprocess
        subprocess.run([sys.executable, "-m", "pip", "install", "faiss-cpu"], check=True)
        import faiss
    
    dimension = embeddings.shape[1]

    # HNSW (Hierarchical Navigable Small World) graph index with IP metric.
    # O(log N) search vs IndexFlatIP's O(N) — ~10x faster at 10k+ vectors
    # for <1% recall loss. METRIC_INNER_PRODUCT matches cosine similarity
    # after the L2-norm below. efConstruction trades build time for graph
    # quality; runtime efSearch is set in nlp_manager.py after load.
    faiss.normalize_L2(embeddings)

    index = faiss.IndexHNSWFlat(dimension, 32, faiss.METRIC_INNER_PRODUCT)
    index.hnsw.efConstruction = 80
    index.add(embeddings)
    
    print(f"  Index type: {type(index).__name__}")
    print(f"  Index size: {index.ntotal} vectors")
    
    # ==========================================
    # Step 4: Save everything
    # ==========================================
    print("\n" + "=" * 60)
    print("STEP 4: Saving processed data...")
    print("=" * 60)
    
    # Save FAISS index
    faiss_path = output_dir / "faiss_index.bin"
    faiss.write_index(index, str(faiss_path))
    print(f"  Saved FAISS index to: {faiss_path}")
    print(f"  Size: {faiss_path.stat().st_size / 1024 / 1024:.1f} MB")
    
    # Save chunk metadata
    metadata_path = output_dir / "chunks_metadata.pkl"
    with open(metadata_path, "wb") as f:
        pickle.dump({
            "chunks": all_chunks,
            "num_chunks": len(all_chunks),
            "num_docs": len(doc_files),
        }, f)
    print(f"  Saved chunk metadata to: {metadata_path}")
    print(f"  Size: {metadata_path.stat().st_size / 1024:.1f} KB")
    
    # ==========================================
    # Step 5: Quick test - test a sample question
    # ==========================================
    print("\n" + "=" * 60)
    print("STEP 5: Testing retrieval on sample questions...")
    print("=" * 60)
    
    # Load the training data and test a few questions
    # Try to find nlp.jsonl near the documents
    jsonl_candidates = [
        documents_dir.parent / "nlp.jsonl",
        Path.home() / "novice" / "nlp" / "nlp.jsonl",
        Path.home() / "advanced" / "nlp" / "nlp.jsonl",
        Path.cwd() / "nlp.jsonl",
    ]
    
    jsonl_path = None
    for p in jsonl_candidates:
        if p.exists():
            jsonl_path = p
            break
    
    if jsonl_path and jsonl_path.exists():
        with open(jsonl_path, "r") as f:
            qa_pairs = [json.loads(line) for line in f if line.strip()]
        
        print(f"  Loaded {len(qa_pairs)} QA pairs for testing")
        
        # Test a few random questions
        import random
        test_samples = random.sample(qa_pairs, min(3, len(qa_pairs)))
        
        for sample in test_samples:
            question = sample["question"]
            expected_doc = sample["source_docs"][0]
            
            # Embed the question with mdbr-leaf-ir's query prefix
            # (recommended by the model card for retrieval quality).
            q_emb = embedder.encode(
                [question],
                convert_to_numpy=True,
                prompt_name="query",
            )
            faiss.normalize_L2(q_emb)
            
            # Search
            scores, indices = index.search(q_emb, 5)
            
            print(f"\n  Question: {question[:80]}...")
            print(f"  Expected doc: {expected_doc}")
            
            for rank, (idx, score) in enumerate(zip(indices[0], scores[0])):
                chunk = all_chunks[idx]
                print(f"    #{rank+1} (score={score:.4f}) {chunk['doc_id']} chunk#{chunk['chunk_id']}: {chunk['text'][:100]}...")
    else:
        print("  No nlp.jsonl found for testing. Skipping validation.")
    
    print("\n" + "=" * 60)
    print("DONE! Training complete.")
    print("=" * 60)
    print(f"\nFiles saved to: {output_dir}")
    print("\nTo use in Docker, make sure the 'data' folder is next to the 'nlp' folder:")
    print(f"  cp -r {output_dir} ~/til-26/nlp/data")


if __name__ == "__main__":
    main()

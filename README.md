# Modular Local RAG Pipeline

A high-performance, modular, and easy-to-run local implementation of the RAG (Retrieval-Augmented Generation) Question-Answering pipeline. Originally built for cloud-based evaluations, this version has been refactored into focused, single-responsibility Python modules designed for local execution and experimentation.

---

## 🏗️ Architecture & Modules

The pipeline has been decomposed into modular components located in the `src/` directory:

- **`src/config.py`**: Central settings (paths, model names, thresholds, RRF parameters).
- **`src/chunker.py`**: Splitting documents into overlapping semantic paragraphs.
- **`src/embedder.py`**: Wrapper for `SentenceTransformer` (generates normalized dense embeddings).
- **`src/enrichment.py`**: Loads pre-computed Gemini metadata (summaries, entity tags, chunk situations).
- **`src/dense_search.py`**: Manages FAISS index checks, direct search, and dynamic indexing.
- **`src/bm25_search.py`**: Implements BM25 lexical search (with accelerated SciPy sparse matrix operations).
- **`src/entity_expander.py`**: Performs canonical entity matching and query expansion.
- **`src/synthetic_questions.py`**: Manages synthetic question indexing and high-confidence shortcut cache.
- **`src/reranker.py`**: Integrates `bge-reranker-base` cross-encoder scoring.
- **`src/generator.py`**: Manages generation prompts, batched LLM text generation (`Qwen2.5-1.5B`), and cleaning/abstentions post-processing.
- **`src/fusion.py`**: Integrates reciprocal rank fusion (RRF) and focuses candidate sentence extractions.
- **`src/pipeline.py`**: The orchestrator (`RAGPipeline`) tying all the modules together.
- **`src/nlp_server.py`**: FastAPI server hosting `/nlp` and `/health` routes.

---

## ⚡ Local Quickstart

### 1. Installation

Install dependencies locally:
```bash
pip install -r requirements.txt
```

### 2. Run the FastAPI Server

Launch the NLP server locally using the root entry script:
```bash
python run.py
```
This runs the server at `http://localhost:5004`. The server eagerly loads the embedding, reranker, and generation models, along with the pre-built indices on startup.

---

## ⚙️ Configuration & Options

All tunable hyperparameters and options live in [src/config.py](file:///Users/ryanchan/Desktop/Brainhack-26-NLP-RAG-Pipeline/src/config.py).

### Toggle LLM Generation
By default, the server runs in **Extractive Fusion Mode** (Tier 1 SQ Shortcut or Tier 2 RRF + sentence-level extraction), which matches the highest-scoring setup in the evaluation harness.

To enable **LLM Generation Mode** (which runs the `Qwen2.5-1.5B-Instruct` model to generate natural-sounding answers), set the `USE_GENERATOR` environment variable:
```bash
USE_GENERATOR=1 python run.py
```

To run with **limited VRAM** (skips loading the LLM generator entirely):
```bash
DISABLE_GENERATOR=1 python run.py
```

---

## 🔄 How to Swap Data

To replace the corpus data with your own datasets:

1. Put your raw documents or processed datasets inside the [data/](file:///Users/ryanchan/Desktop/Brainhack-26-NLP-RAG-Pipeline/data) folder.
2. The core files loaded by the pipeline are:
   - `faiss_index.bin` (Dense search index)
   - `chunks_metadata.pkl` (Document chunks)
   - `enriched_metadata.json` (Gemini enrichment data)
   - `canonical_entities.json` (Canonical entity variant lists)
3. If you do not have pre-built index files, you can place raw texts and the pipeline will automatically chunk and build a new FAISS index in-memory on startup.
4. If you have offline preprocessing scripts, run them first from the `scripts/` directory to rebuild the data assets (e.g. `python scripts/setup_data.py`).

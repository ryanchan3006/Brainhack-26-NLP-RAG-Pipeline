"""FastAPI server running the modular RAG pipeline."""

import asyncio
import logging
import os
from typing import Any, List, Dict
from fastapi import FastAPI, Request

from pipeline import RAGPipeline

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)

app = FastAPI()
pipeline = RAGPipeline()
logger = logging.getLogger(__name__)

# Tracks load status for evaluation harness compatibility: "idle" | "loaded" | "failed"
load_status = "idle"

@app.on_event("startup")
def startup_event():
    """Eagerly load models and pre-built indices on startup to minimize request-time latency."""
    global load_status
    logger.info("Server starting up. Eagerly loading pipeline...")
    try:
        pipeline.load()
        load_status = "loaded"
        logger.info("Pipeline eagerly loaded on startup.")
    except Exception as e:
        logger.exception("Failed to eager-load pipeline on startup")
        load_status = "failed"

@app.post("/nlp")
async def nlp(request: Request) -> Dict[str, List[Any]]:
    """Primary API endpoint for evaluation harness.

    Supports:
    1. Corpus loading (instances contain 'documents')
    2. Status polling (instances contain 'poll')
    3. Batched QA (instances contain 'question')
    """
    global load_status
    inputs_json = await request.json()
    first = inputs_json["instances"][0]

    # Case 1: Ingest/reconcile corpus documents
    if first.get("documents") is not None:
        if load_status != "loaded":
            try:
                pipeline.load(first["documents"])
                load_status = "loaded"
            except Exception as e:
                logger.exception("Corpus load failed")
                load_status = "failed"
        else:
            # Quick reconciliation of unseen documents
            docs = first["documents"]
            if docs:
                await asyncio.to_thread(pipeline._augment_with_unseen_documents, docs)
                # Rebuild dynamic indices
                await asyncio.to_thread(pipeline.bm25_searcher.build, pipeline.chunks, pipeline.enriched_metadata)
                await asyncio.to_thread(pipeline.sq_searcher.build, pipeline.chunks, pipeline.enriched_metadata, pipeline.embedder)
        return {"predictions": [{"status": load_status}]}

    # Case 2: Status polling
    if first.get("poll") is not None:
        return {"predictions": [{"status": load_status}]}

    # Case 3: Batched QA execution
    questions = [
        instance["question"]
        for instance in inputs_json["instances"]
        if "question" in instance
    ]
    
    # Run generative QA if USE_GENERATOR environment variable is enabled
    use_generator = os.environ.get("USE_GENERATOR", "0") == "1"
    predictions = await asyncio.to_thread(pipeline.query_batch, questions, use_generator=use_generator)

    return {"predictions": predictions}

@app.get("/health")
def health() -> Dict[str, str]:
    return {"message": "health ok"}

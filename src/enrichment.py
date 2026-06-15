"""Helper functions for loading and applying Gemini enriched metadata."""

import json
import logging
from pathlib import Path
from typing import Dict, Any, List

logger = logging.getLogger(__name__)

def load_enriched_metadata(enriched_path: Path) -> Dict[str, Any]:
    """Load Gemini-generated enriched metadata (summaries, tags, chunk-level Q&A)."""
    enriched_metadata = {}
    if enriched_path.exists():
        try:
            with open(enriched_path, "r", encoding="utf-8") as f:
                enriched_metadata = json.load(f)
            logger.info(f"Loaded enriched metadata for {len(enriched_metadata)} documents")
        except Exception as e:
            logger.error(f"Failed to load enriched metadata from {enriched_path}: {e}")
    else:
        logger.info(f"No enriched metadata found at {enriched_path} (running without Gemini tags)")
    return enriched_metadata

def build_enriched_chunk_text(
    chunk: Dict[str, Any],
    enriched_metadata: Dict[str, Any],
    max_prefix_words: int = 40,
) -> str:
    """Prepend Gemini-generated enrichment (doc summary, entities, chunk-level tag) to chunk text.

    Allows dense vector search to capture topical signal beyond the raw chunk prose.
    Capped at max_prefix_words to prevent the prefix from dominating the embedding.
    """
    text = chunk.get("text", "") or ""
    doc_id = chunk.get("doc_id", "") or ""
    
    if not enriched_metadata:
        return text
        
    meta = enriched_metadata.get(doc_id)
    if not meta:
        return text

    parts: List[str] = []
    summary = (meta.get("summary") or "").strip()
    if summary:
        parts.append(summary)
        
    entities = meta.get("entities") or []
    if entities:
        # Cap entity count so the prefix stays short
        parts.append("Entities: " + ", ".join(str(e) for e in entities[:10]))
        
    chunk_id_str = str(chunk.get("chunk_id", ""))
    chunk_tag = (meta.get("chunks", {}).get(chunk_id_str, "") or "").strip()
    if chunk_tag:
        parts.append(chunk_tag)

    if not parts:
        return text

    prefix = " | ".join(parts)
    prefix_words = prefix.split()
    if len(prefix_words) > max_prefix_words:
        prefix = " ".join(prefix_words[:max_prefix_words])
        
    return prefix + "\n\n" + text

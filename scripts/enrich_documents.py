"""
Offline document enrichment using Google Gemini 3.0.

This script sends each document to Gemini to extract:
  - A concise summary (2-3 sentences)
  - Key entities (people, places, organizations, technology)
  - Topic tags (e.g., "history", "politics", "technology")

The enriched metadata is saved to enriched_metadata.json and used by
train.py to create better FAISS embeddings.

IMPORTANT: This runs BEFORE the Docker build. The container has NO internet.

Usage:
    # Set your API key first:
    export GEMINI_API_KEY="your-key-here"

    # Then run:
    python nlp/src/enrich_documents.py /path/to/documents/

    # Or let it auto-detect:
    python nlp/src/enrich_documents.py
"""

import json
import os
import sys
import time
from pathlib import Path

# Add current dir to path so we can import train.py's chunk logic
sys.path.append(str(Path(__file__).resolve().parent))
from train import chunk_document


def find_documents_dir() -> Path:
    """Find the documents directory. Same logic as train.py."""
    if len(sys.argv) > 1:
        path = Path(sys.argv[1])
        if path.exists():
            return path

    script_dir = Path(__file__).resolve().parent
    repo_root = script_dir.parent.parent

    candidates = [
        repo_root.parent / "documents",
        repo_root.parent / "data" / "documents",
        Path.home() / "novice" / "nlp" / "documents",
        Path.home() / "advanced" / "nlp" / "documents",
        Path("/home/jupyter/novice/nlp/documents"),
        Path("/home/jupyter/advanced/nlp/documents"),
        Path(".") / "documents",
    ]

    for path in candidates:
        resolved = path.resolve()
        if resolved.exists() and any(resolved.glob("*.txt")):
            return resolved

    print("ERROR: Could not find documents directory!")
    print(f"Please provide the path as an argument:")
    print(f"  python {sys.argv[0]} /path/to/documents/")
    sys.exit(1)


def enrich_document(client, model_name: str, doc_id: str, text: str) -> dict:
    """Send a single document to Gemini for enrichment.

    Args:
        client: The Gemini client
        model_name: Which Gemini model to use
        doc_id: Document identifier (e.g., "DOC-0001")
        text: Full document text

    Returns:
        Dict with summary, entities, and tags
    """
    # Truncate very long documents to stay within context limits
    max_chars = 30000
    if len(text) > max_chars:
        text = text[:max_chars] + "\n[... truncated ...]"

    prompt = f"""Analyze this document and return a JSON object with exactly these fields:

1. "summary": A highly detailed 3-4 sentence summary capturing the core facts, plot points, and significance of the text.
2. "entities": A list of key named entities. You MUST prioritize extracting: Characters (e.g., Dr. Hiran Voss), Megacorporations/Organizations (e.g., Wampa Robotics, CGC), Locations (e.g., Haven), Technologies, and Events (e.g., Cordial Entente). Maximum 20 entities.
3. "tags": A list of 5-8 specific topic tags. You MUST include timeline/era markers if present (e.g., "28 PCE", "Post-Cascade Era") as well as thematic tags.

Return ONLY the valid JSON object, no markdown formatting, no code fences.

Document ID: {doc_id}
Document text:
{text}"""

    try:
        response = client.models.generate_content(
            model=model_name,
            contents=prompt,
        )

        # Parse the JSON response
        response_text = response.text.strip()

        # Clean up common formatting issues
        if response_text.startswith("```"):
            # Remove markdown code fences
            lines = response_text.split("\n")
            response_text = "\n".join(
                line for line in lines
                if not line.strip().startswith("```")
            )

        result = json.loads(response_text)

        # Validate structure
        return {
            "summary": result.get("summary", ""),
            "entities": result.get("entities", []),
            "tags": result.get("tags", []),
        }

    except json.JSONDecodeError as e:
        print(f"  WARNING: Failed to parse JSON for {doc_id}: {e}")
        print(f"  Raw response: {response_text[:200]}")
        return {"summary": "", "entities": [], "tags": []}
    except Exception as e:
        print(f"  ERROR processing {doc_id}: {e}")
        return {"summary": "", "entities": [], "tags": []}


def generate_chunk_qa(
    client, model_name: str, doc_id: str, doc_text: str, chunks: list[dict]
) -> dict:
    """Generate synthetic Q/A pairs for every chunk in a document.

    These pairs become retrieval hooks: at runtime we index the questions
    in BM25 and a separate FAISS index over their embeddings. User queries
    that look like the synthetic questions hit them directly, which is a
    much stronger signal than user-query-vs-declarative-prose similarity.

    Returns dict[chunk_id_str, list[{"q": str, "a": str}]].
    """
    context_text = doc_text[:15000]

    chunks_str = ""
    for c in chunks:
        chunks_str += f"\n----\nchunk_id: {c['chunk_id']}\n{c['text']}\n"

    expected_keys = [str(c["chunk_id"]) for c in chunks]
    shape_hint = "{" + ", ".join(f'"{k}": [...]' for k in expected_keys) + "}"

    prompt = f"""You are generating training-data style question/answer pairs over a worldbuilding/lore corpus.

For each chunk below, write 4-5 question/answer pairs that the chunk can answer.
Rules:
- Questions must be answerable solely from that chunk's content.
- Vary question forms (who / what / when / where / why / how / how-many).
- Answers must be SHORT factual extracts (max 15 words — often just a name, date, or short phrase).
- Avoid yes/no questions.
- Do NOT reference "the chunk" or "this passage" in the questions.
- Do NOT generate placeholder questions like "What does this chunk discuss?".

Return ONLY a JSON object. Keys MUST be BARE numeric chunk_id values as strings — for example "0", "1", "2" — NOT "CHUNK 0" or "chunk_0". Values are arrays of {{"q": "...", "a": "..."}} objects.

Expected output shape for this document:
{shape_hint}

DOCUMENT CONTEXT (for disambiguation, do NOT generate from this — only from the chunks below):
{context_text}

CHUNKS TO PROCESS:
{chunks_str}"""

    try:
        response = client.models.generate_content(model=model_name, contents=prompt)
        response_text = response.text.strip()
        if response_text.startswith("```"):
            lines = response_text.split("\n")
            response_text = "\n".join(line for line in lines if not line.strip().startswith("```"))
        result = json.loads(response_text)
    except Exception as e:
        print(f"  WARNING: Failed chunk Q/A generation for {doc_id}: {e}")
        return {}

    # Normalise keys ("CHUNK 0" → "0") and sanitise values.
    import re as _re
    normalised: dict[str, list[dict]] = {}
    for k, v in result.items():
        m = _re.match(r"^\s*chunk[_\s\-]*(\d+)\s*$", str(k), _re.IGNORECASE)
        new_k = m.group(1) if m else str(k)
        if not isinstance(v, list):
            continue
        cleaned = []
        for qa in v:
            if not isinstance(qa, dict):
                continue
            q = qa.get("q") or qa.get("question") or ""
            a = qa.get("a") or qa.get("answer") or ""
            q = str(q).strip()
            a = str(a).strip()
            if q and a:
                cleaned.append({"q": q, "a": a})
        if cleaned:
            normalised[new_k] = cleaned
    return normalised


def canonicalize_entities(client, model_name: str, entities: list[str]) -> dict:
    """Cluster entity-name variants into canonical groups.

    Sends every unique entity string to Gemini in one call (Gemini's
    context is plenty large for this) and asks for groupings. The result
    is used at retrieval time to expand the BM25 query with canonical
    forms — so a user query mentioning "Voss" can hit chunks that index
    "Dr. Hiran Voss" instead.
    """
    if not entities:
        return {}

    entities_str = "\n".join(f"- {e}" for e in sorted(entities))

    prompt = f"""Below is a list of entity names extracted from a worldbuilding/lore corpus. Many are variants referring to the same real-world thing (e.g. "Dr. Hiran Voss" vs "Hiran Voss" vs "Voss" vs "the founder").

Group entities that refer to the same thing. Use the most complete/formal version as the canonical key. Include the canonical name itself in the variants list.

Rules:
- Only group entities you are confident refer to the same thing from naming alone.
- Do NOT speculate based on plot context — when in doubt, leave them separate.
- Entities with no variants (single mention) should be OMITTED entirely.

Return ONLY a JSON object mapping canonical names to lists of variant strings:
{{
  "Dr. Hiran Voss": ["Dr. Hiran Voss", "Hiran Voss", "Dr. Voss", "Voss"],
  "Cordial Entente": ["Cordial Entente", "the Entente"]
}}

ENTITIES:
{entities_str}"""

    try:
        response = client.models.generate_content(model=model_name, contents=prompt)
        response_text = response.text.strip()
        if response_text.startswith("```"):
            lines = response_text.split("\n")
            response_text = "\n".join(line for line in lines if not line.strip().startswith("```"))
        result = json.loads(response_text)
    except Exception as e:
        print(f"  WARNING: Failed entity canonicalisation: {e}")
        return {}

    cleaned: dict[str, list[str]] = {}
    for canonical, variants in result.items():
        if not isinstance(variants, list):
            continue
        clean_variants = [str(v).strip() for v in variants if v and str(v).strip()]
        if clean_variants and len(clean_variants) >= 2:
            cleaned[str(canonical).strip()] = clean_variants
    return cleaned


def enrich_document_chunks(client, model_name: str, doc_id: str, doc_text: str, chunks: list[dict]) -> dict:
    """Send all chunks for a document to get contextual tags in one API call.

    The output dict is keyed by chunk_id AS A BARE NUMERIC STRING ("0", "1",
    ...) so it lines up with the lookup in nlp_manager._build_messages and
    nlp_manager._build_bm25_index. Earlier versions of this prompt used
    "--- CHUNK 0 ---" as the delimiter, and Gemini latched onto that as
    the JSON key — producing keys like "CHUNK 0" that nothing else in the
    pipeline looks up. The delimiter and requirement are now explicit.
    """
    # Truncate doc_text if too long just for context
    context_text = doc_text[:20000]

    # Format chunks. The delimiter does NOT contain the chunk_id so Gemini
    # can't mistake it for the key. The chunk_id is given explicitly on
    # its own line as `chunk_id: N`.
    chunks_str = ""
    for c in chunks:
        chunks_str += f"\n----\nchunk_id: {c['chunk_id']}\n{c['text']}\n"

    # Build an explicit example of the expected output shape using THIS
    # doc's chunk_ids, so the model can't drift on the key format.
    expected_keys = [str(c["chunk_id"]) for c in chunks]
    example_pairs = ", ".join(f'"{k}": "<tag for chunk {k}>"' for k in expected_keys)

    prompt = f"""You are a data enrichment assistant. Below is the full document text for context, followed by several specific chunks extracted from it.
For each chunk, provide a 1-sentence "Situation Tag" describing the specific action, event, or specific lore detailed in that chunk.

Return ONLY a JSON object. The keys MUST be the BARE numeric chunk_id values as strings — for example "0", "1", "2" — NOT "CHUNK 0" or "chunk_0". The values are the 1-sentence tags. No markdown formatting, no code fences.

Expected output shape for this document:
{{{example_pairs}}}

--- DOCUMENT CONTEXT ---
{context_text}

--- CHUNKS TO TAG ---
{chunks_str}"""

    try:
        response = client.models.generate_content(
            model=model_name,
            contents=prompt,
        )
        response_text = response.text.strip()
        if response_text.startswith("```"):
            lines = response_text.split("\n")
            response_text = "\n".join(line for line in lines if not line.strip().startswith("```"))
        result = json.loads(response_text)
        # Defensive: normalise any "CHUNK N" / "chunk_N" keys to "N" in
        # case the model ignores the instruction. Mirrors the logic in
        # fix_chunk_keys.py.
        import re as _re
        normalised = {}
        for k, v in result.items():
            m = _re.match(r"^\s*chunk[_\s\-]*(\d+)\s*$", str(k), _re.IGNORECASE)
            normalised[m.group(1) if m else str(k)] = v
        return normalised
    except Exception as e:
        print(f"  WARNING: Failed chunk tagging for {doc_id}: {e}")
        return {}


def main():
    # Check for API key
    api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    if not api_key:
        print("ERROR: No API key found!")
        print("Set one of these environment variables:")
        print("  export GEMINI_API_KEY='your-key-here'")
        print("  export GOOGLE_API_KEY='your-key-here'")
        sys.exit(1)

    # Initialize Gemini client
    try:
        from google import genai
        client = genai.Client(api_key=api_key)
    except ImportError:
        print("Installing google-genai package...")
        import subprocess
        subprocess.run([sys.executable, "-m", "pip", "install", "google-genai"], check=True)
        from google import genai
        client = genai.Client(api_key=api_key)

    model_name = "gemini-3.1-flash-lite"

    # Find documents
    documents_dir = find_documents_dir()
    print(f"Documents directory: {documents_dir}")

    # Output path
    output_dir = Path.cwd() / "data"
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "enriched_metadata.json"

    # Load existing progress (resume support)
    enriched = {}
    if output_path.exists():
        with open(output_path, "r") as f:
            enriched = json.load(f)
        print(f"Loaded {len(enriched)} previously enriched documents (will skip them)")

    # Process all documents
    doc_files = sorted(documents_dir.glob("*.txt"))
    total = len(doc_files)
    print(f"Found {total} documents to process")

    skipped = 0
    processed = 0
    errors = 0

    for i, doc_file in enumerate(doc_files):
        doc_id = doc_file.stem  # e.g., "DOC-0001"

        # Read document
        with open(doc_file, "r", encoding="utf-8") as f:
            text = f.read()

        print(f"[{i+1}/{total}] {doc_id} ", end="")

        if doc_id not in enriched:
            enriched[doc_id] = {}
            
        needs_save = False

        # 1. Check Document Level Tagging
        if not enriched[doc_id].get("summary"):
            print("[Doc Tagging]...", end=" ")
            result = enrich_document(client, model_name, doc_id, text)
            enriched[doc_id].update(result)
            if result.get("summary"):
                needs_save = True
                print("OK ", end="")
            else:
                print("FAILED ", end="")
        else:
            print("[Doc: OK]", end=" ")

        # 2. Check Chunk Level Tagging
        chunks = chunk_document(text, doc_id)
        existing_chunks = enriched[doc_id].get("chunks", {})

        # If chunks are missing or count doesn't match, we need to tag chunks
        if len(existing_chunks) != len(chunks):
            print("[Chunk Tagging]...", end=" ")
            chunk_tags = enrich_document_chunks(client, model_name, doc_id, text, chunks)
            enriched[doc_id]["chunks"] = chunk_tags
            if chunk_tags:
                needs_save = True
                print(f"OK ({len(chunk_tags)} tags) ", end="")
            else:
                print("FAILED ", end="")
        else:
            print(f"[Chunks: OK ({len(existing_chunks)})]", end=" ")

        # 3. Check Synthetic Q/A Generation (one API call per doc, batched
        # across all of its chunks). This is the retrieval-side bridge —
        # at runtime we BM25-index and FAISS-embed these questions so a
        # user query matching a pre-generated question is a near-direct hit.
        existing_qa = enriched[doc_id].get("chunk_qa", {})
        if len(existing_qa) != len(chunks):
            print("[Q/A Gen]...", end=" ")
            chunk_qa = generate_chunk_qa(client, model_name, doc_id, text, chunks)
            enriched[doc_id]["chunk_qa"] = chunk_qa
            if chunk_qa:
                needs_save = True
                total_pairs = sum(len(v) for v in chunk_qa.values())
                print(f"OK ({total_pairs} Q/A across {len(chunk_qa)} chunks) ", end="")
            else:
                print("FAILED ", end="")
        else:
            total_pairs = sum(len(v) for v in existing_qa.values())
            print(f"[Q/A: OK ({total_pairs})]", end=" ")

        print("") # New line

        if needs_save:
            # Save progress after every document (resume-safe)
            with open(output_path, "w") as f:
                json.dump(enriched, f, indent=2)
            
            # Rate limiting — Lite tier is 15 RPM (1 request every 4 seconds)
            # Only sleep if we actually made API calls
            time.sleep(4.5)

    # Final summary
    print(f"\n{'='*60}")
    print(f"Enrichment complete!")
    print(f"{'='*60}")
    print(f"  Total in metadata: {len(enriched)}")
    print(f"  Saved to: {output_path}")

    # ==========================================
    # Step 4: Cross-document entity canonicalisation (one final Gemini call)
    # ==========================================
    # Gather every unique entity string across all docs and ask Gemini to
    # cluster them into canonical groups. Used at retrieval time to expand
    # the BM25 query so "Voss" hits chunks that index "Dr. Hiran Voss" etc.
    canonical_path = output_dir / "canonical_entities.json"
    if canonical_path.exists():
        with open(canonical_path, "r") as f:
            canonical = json.load(f)
        print(f"\n[Entity Canonicalisation: SKIP (already exists, {len(canonical)} groups)]")
    else:
        print(f"\n{'='*60}")
        print("Cross-doc entity canonicalisation...")
        print(f"{'='*60}")
        all_entities: set[str] = set()
        for meta in enriched.values():
            for e in meta.get("entities", []) or []:
                if e and isinstance(e, str):
                    all_entities.add(e.strip())
        print(f"  Collected {len(all_entities)} unique entities across all docs")
        if all_entities:
            canonical = canonicalize_entities(client, model_name, sorted(all_entities))
            with open(canonical_path, "w") as f:
                json.dump(canonical, f, indent=2)
            print(f"  ✅ Built {len(canonical)} canonical entity groups")
            print(f"  Saved to: {canonical_path}")
            # Show a sample
            if canonical:
                sample_key = next(iter(canonical))
                print(f"  Sample: {sample_key!r} -> {canonical[sample_key]}")
        else:
            print("  No entities to canonicalise.")

    # Show a sample doc
    sample_id = list(enriched.keys())[0]
    sample = enriched[sample_id]
    print(f"\nSample doc enrichment ({sample_id}):")
    print(f"  Summary: {sample.get('summary', '')[:120]}...")
    print(f"  Entities: {sample.get('entities', [])[:5]}")
    print(f"  Tags: {sample.get('tags', [])}")
    if sample.get("chunk_qa"):
        first_chunk = next(iter(sample["chunk_qa"]))
        first_qa = sample["chunk_qa"][first_chunk][:2]
        print(f"  Sample Q/A (chunk {first_chunk}): {first_qa}")


if __name__ == "__main__":
    main()

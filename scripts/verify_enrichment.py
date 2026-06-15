"""
Verify enrichment completeness.

Cross-checks three sources of truth:
  1. Documents folder (the .txt files train.py reads from)
  2. enriched_metadata.json (Gemini-generated, written by enrich_documents.py)
  3. chunks_metadata.pkl (FAISS-aligned chunks, written by train.py)

Reports per-doc and per-chunk completeness, plus any drift between sources.

Usage:
    cd ~/til-26
    python nlp/src/verify_enrichment.py                                 # auto-detect
    python nlp/src/verify_enrichment.py /home/jupyter/novice/nlp/documents
"""

import json
import pickle
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent))
from train import chunk_document, find_documents_dir


def main():
    documents_dir = find_documents_dir()
    print(f"📂 Documents directory: {documents_dir}")

    data_dir = Path.cwd() / "data"
    enriched_path = data_dir / "enriched_metadata.json"
    pkl_path = data_dir / "chunks_metadata.pkl"

    if not enriched_path.exists():
        print(f"❌ {enriched_path} not found. Run enrich_documents.py first.")
        sys.exit(1)

    # ---- Load all three sources ----
    with open(enriched_path) as f:
        enriched = json.load(f)

    pkl = None
    if pkl_path.exists():
        with open(pkl_path, "rb") as f:
            pkl = pickle.load(f)
        print(f"📦 Loaded chunks_metadata.pkl ({pkl['num_docs']} docs / {pkl['num_chunks']} chunks)")
    else:
        print(f"⚠️  {pkl_path} not found — pkl cross-check will be skipped.")

    doc_files = sorted(documents_dir.glob("*.txt"))
    print(f"📄 {len(doc_files)} .txt files found")
    print(f"🧠 {len(enriched)} enriched entries found")
    print()

    # ---- Per-doc completeness ----
    missing_docs = []           # docs in folder but not in enriched
    missing_summary = []        # entries with empty summary
    missing_entities = []
    missing_tags = []
    missing_chunks_dict = []    # entries with no "chunks" sub-dict
    chunk_count_mismatch = []   # entries where chunk_count != re-chunk count
    untagged_chunks = []        # (doc_id, chunk_id) pairs with empty/missing tag

    pkl_chunk_counts = {}       # doc_id -> number of chunks in pkl
    if pkl:
        for c in pkl["chunks"]:
            pkl_chunk_counts[c["doc_id"]] = pkl_chunk_counts.get(c["doc_id"], 0) + 1

    for doc_file in doc_files:
        doc_id = doc_file.stem

        if doc_id not in enriched:
            missing_docs.append(doc_id)
            continue

        meta = enriched[doc_id]

        if not meta.get("summary"):
            missing_summary.append(doc_id)
        if not meta.get("entities"):
            missing_entities.append(doc_id)
        if not meta.get("tags"):
            missing_tags.append(doc_id)

        # Re-chunk to get the canonical chunk_ids
        with open(doc_file, "r", encoding="utf-8") as f:
            text = f.read()
        expected_chunks = chunk_document(text, doc_id)
        expected_ids = {str(c["chunk_id"]) for c in expected_chunks}

        chunks_dict = meta.get("chunks")
        if not isinstance(chunks_dict, dict):
            missing_chunks_dict.append(doc_id)
            continue

        actual_ids = set(chunks_dict.keys())
        if expected_ids != actual_ids:
            chunk_count_mismatch.append(
                f"{doc_id}: expected={sorted(expected_ids)} actual={sorted(actual_ids)}"
            )

        for cid in expected_ids:
            tag = chunks_dict.get(cid, "")
            if not (tag and tag.strip()):
                untagged_chunks.append((doc_id, cid))

        # pkl cross-check: count of chunks matches
        if pkl and doc_id in pkl_chunk_counts:
            if pkl_chunk_counts[doc_id] != len(expected_chunks):
                # This means train.py and enrich_documents.py disagree about
                # the chunking parameters — should never happen since they
                # share chunk_document().
                chunk_count_mismatch.append(
                    f"{doc_id}: pkl={pkl_chunk_counts[doc_id]} re-chunk={len(expected_chunks)}"
                )

    # ---- Stale entries (in enriched but not on disk) ----
    on_disk_ids = {f.stem for f in doc_files}
    stale_enrichments = [d for d in enriched if d not in on_disk_ids]

    # ---- Report ----
    def section(title, items, fmt=lambda x: f"  - {x}", limit=10):
        ok = not items
        emoji = "✅" if ok else "❌"
        print(f"{emoji} {title}: {len(items)}")
        if items:
            shown = items[:limit]
            for it in shown:
                print(fmt(it))
            if len(items) > limit:
                print(f"  ... ({len(items) - limit} more)")
        print()

    section("Missing doc enrichments (in folder but NOT enriched)", missing_docs)
    section("Stale doc enrichments (enriched but NOT in folder)", stale_enrichments)
    section("Empty summary", missing_summary)
    section("Empty entities", missing_entities)
    section("Empty tags", missing_tags)
    section("Missing 'chunks' sub-dict (per-chunk tags never generated)", missing_chunks_dict)
    section("Chunk-id set mismatch (chunks dict ≠ re-chunked ids)", chunk_count_mismatch)
    section("Untagged chunks (empty chunk-level tag)", untagged_chunks,
            fmt=lambda t: f"  - {t[0]} chunk#{t[1]}")

    total_problems = (
        len(missing_docs) + len(missing_summary) + len(missing_entities) +
        len(missing_tags) + len(missing_chunks_dict) + len(chunk_count_mismatch) +
        len(untagged_chunks) + len(stale_enrichments)
    )

    print("=" * 60)
    if total_problems == 0:
        print("🎉 ALL GOOD. Every doc and chunk is fully enriched.")
    else:
        print(f"⚠️  {total_problems} issue(s) found across all categories above.")
        print()
        print("To fix:")
        if missing_docs or missing_summary or missing_entities or missing_tags \
                or missing_chunks_dict or untagged_chunks:
            print("  - Re-run: python nlp/src/enrich_documents.py")
            print("    (it skips already-complete docs, so re-running is safe)")
        if chunk_count_mismatch:
            print("  - chunk_id mismatch means train.py and enrich_documents.py")
            print("    used different chunking params. Make sure both import")
            print("    chunk_document from train.py with default args.")
        if stale_enrichments:
            print("  - Stale entries are harmless but waste disk; you can")
            print("    optionally prune them with a one-line edit to the json.")
    print("=" * 60)

    # Exit code = number of problem categories (for CI / scripting)
    sys.exit(0 if total_problems == 0 else 1)


if __name__ == "__main__":
    main()

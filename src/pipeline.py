"""Main pipeline orchestrator for the modular local RAG system."""

import logging
import pickle
import time
from pathlib import Path
from typing import List, Dict, Any, Optional, Set
import numpy as np
import torch

import config
from chunker import chunk_documents, chunk_document, normalize_document
from enrichment import load_enriched_metadata, build_enriched_chunk_text
from embedder import Embedder
from dense_search import DenseSearcher
from bm25_search import BM25Searcher
from entity_expander import EntityExpander
from synthetic_questions import SyntheticQuestionSearcher
from reranker import Reranker
from generator import Generator
from fusion import build_focused_answer, get_top_unique_doc_ids

logger = logging.getLogger(__name__)

class RAGPipeline:
    """Orchestrator class coordinating all components of the RAG pipeline."""

    def __init__(self, data_dir: Optional[Path] = None):
        self.data_dir = Path(data_dir) if data_dir else config.DATA_DIR
        self.device = torch.device(config.FORCE_DEVICE if config.FORCE_DEVICE else ("cuda" if torch.cuda.is_available() else "cpu"))
        logger.info(f"RAGPipeline initialized on device: {self.device}")

        # Core state
        self.loaded = False
        self.chunks: List[Dict[str, Any]] = []
        self.enriched_metadata: Dict[str, Any] = {}
        self.harness_doc_ids: Set[str] = set()

        # Component placeholders
        self.embedder: Optional[Embedder] = None
        self.dense_searcher: Optional[DenseSearcher] = None
        self.bm25_searcher: Optional[BM25Searcher] = None
        self.entity_expander: Optional[EntityExpander] = None
        self.sq_searcher: Optional[SyntheticQuestionSearcher] = None
        self.reranker: Optional[Reranker] = None
        self.generator: Optional[Generator] = None

        # Configuration constants
        self.chunk_size = config.CHUNK_SIZE
        self.chunk_overlap = config.CHUNK_OVERLAP
        self.answer_top_k = config.ANSWER_TOP_K
        self.doc_top_k = config.DOC_TOP_K
        self.retrieval_pool_size = config.RETRIEVAL_POOL_SIZE
        self.rrf_k = config.RRF_K
        self.sq_shortcut_threshold = config.SQ_SHORTCUT_THRESHOLD
        self.use_bm25 = config.USE_BM25

    def load(self, documents: Optional[List[Dict[str, Any]]] = None) -> None:
        """Eagerly load pre-built indices, models, and optionally ingest new documents."""
        start_time = time.time()
        logger.info("Starting pipeline load...")

        # 1. Initialize Embedder
        self.embedder = Embedder(config.EMBEDDING_MODEL, device=str(self.device))

        # 2. Load metadata chunks
        metadata_path = self.data_dir / "chunks_metadata.pkl"
        if metadata_path.exists():
            try:
                with open(metadata_path, "rb") as f:
                    metadata = pickle.load(f)
                self.chunks = metadata.get("chunks", [])
                logger.info(f"Loaded {len(self.chunks)} chunks from {metadata_path}")
            except Exception as e:
                logger.error(f"Failed to load chunk metadata from {metadata_path}: {e}")
        else:
            logger.warning(f"Chunk metadata not found at {metadata_path}")

        # 3. Load Gemini Enriched Metadata
        enriched_path = self.data_dir / "enriched_metadata.json"
        self.enriched_metadata = load_enriched_metadata(enriched_path)

        # 4. Load Canonical Entities for Expansion
        canonical_path = self.data_dir / "canonical_entities.json"
        self.entity_expander = EntityExpander(canonical_path)

        # 5. Initialize Dense Searcher (FAISS)
        faiss_path = self.data_dir / "faiss_index.bin"
        self.dense_searcher = DenseSearcher(faiss_path)

        # Re-build index from chunks if missing or if dimensions mismatch
        if self.dense_searcher.index is None and self.chunks:
            self.dense_searcher.rebuild_from_chunks(self.chunks, self.enriched_metadata, self.embedder)
        elif self.dense_searcher.index is not None and self.chunks:
            # Check dimensions match
            probe = self.embedder.encode_queries(["dimension check"])
            embedder_dim = probe.shape[1]
            index_dim = self.dense_searcher.dimension
            if embedder_dim != index_dim:
                logger.warning(f"FAISS index dim ({index_dim}) != embedder dim ({embedder_dim}). Rebuilding FAISS index.")
                self.dense_searcher.rebuild_from_chunks(self.chunks, self.enriched_metadata, self.embedder)
            else:
                logger.info(f"FAISS dim check OK — embedder={embedder_dim} matches index={index_dim}")

        # 6. Reconcile evaluation harness documents (augment index with unseen documents)
        if documents:
            self._augment_with_unseen_documents(documents)

        # 7. Initialize BM25 Searcher
        self.bm25_searcher = BM25Searcher()
        if self.chunks:
            self.bm25_searcher.build(self.chunks, self.enriched_metadata)

        # 8. Initialize Synthetic Question Index
        self.sq_searcher = SyntheticQuestionSearcher()
        if self.chunks:
            self.sq_searcher.build(self.chunks, self.enriched_metadata, self.embedder)

        # 9. Load Reranker Cross-Encoder model
        self.reranker = Reranker(config.RERANKER_MODEL, device=str(self.device))

        # 10. Load Generator LLM
        self.generator = Generator(config.GENERATOR_MODEL, device=str(self.device))

        self.loaded = True
        logger.info(f"Pipeline loaded successfully in {time.time() - start_time:.1f}s")

    def _augment_with_unseen_documents(self, documents: List[Dict[str, Any]]) -> None:
        """Chunk and embed unseen evaluation docs, then append them to the FAISS index."""
        if not self.chunks or self.dense_searcher.index is None or self.embedder is None:
            return

        existing_doc_ids = {c["doc_id"] for c in self.chunks}
        unseen_docs: List[Tuple[str, str]] = []

        for i, doc in enumerate(documents):
            doc_id, text = normalize_document(doc, i)
            if not doc_id:
                continue
            self.harness_doc_ids.add(doc_id)
            if doc_id not in existing_doc_ids and text:
                unseen_docs.append((doc_id, text))

        logger.info(
            f"Corpus reconciliation: harness docs={len(documents)}, "
            f"pre-existing={len(existing_doc_ids)}, unseen docs to embed={len(unseen_docs)}"
        )

        if not unseen_docs:
            return

        # Chunk unseen documents
        new_chunks: List[Dict[str, Any]] = []
        for doc_id, text in unseen_docs:
            new_chunks.extend(chunk_document(text, doc_id, self.chunk_size, self.chunk_overlap))

        if not new_chunks:
            logger.warning("Unseen documents produced 0 chunks. Skipping augmentation.")
            return

        logger.info(f"Embedding {len(new_chunks)} augmented chunks from unseen docs...")
        texts = [
            build_enriched_chunk_text(c, self.enriched_metadata)
            for c in new_chunks
        ]
        
        embeddings = self.embedder.encode_documents(texts)
        self.dense_searcher.augment_index(embeddings)
        self.chunks.extend(new_chunks)
        logger.info(f"Augmentation complete. Main chunks count: {len(self.chunks)}")

    def query(self, question: str, use_generator: bool = False) -> Dict[str, Any]:
        """Query the pipeline for a single question.

        Returns:
            {"documents": List[str], "answer": str}
        """
        results = self.query_batch([question], use_generator=use_generator)
        return results[0]

    def query_batch(self, questions: List[str], use_generator: bool = False) -> List[Dict[str, Any]]:
        """Run batch queries with RRF fusion, SQ shortcuts, reranking, and generation options."""
        if not self.loaded:
            logger.warning("Pipeline is not loaded yet!")
            return [{"documents": [], "answer": ""} for _ in questions]
        if not questions:
            return []

        pool_size = self.retrieval_pool_size
        rrf_k = self.rrf_k

        # 1. Encode batch queries
        q_embs = self.embedder.encode_queries(questions)

        # 2. Try Synthetic Question Shortcut
        shortcut_results = self.sq_searcher.try_shortcut(
            questions, q_embs, self.harness_doc_ids, threshold=self.sq_shortcut_threshold, top_k_for_docs=pool_size
        )
        
        # Determine shortcut mask
        shortcut_mask = np.array([res is not None for res in shortcut_results], dtype=bool)

        # 3. Dense search across all queries
        vec_scores_all, vec_indices_all = self.dense_searcher.search(q_embs, pool_size)

        # 4. BM25 score batched queries
        needs_full_idx = np.flatnonzero(~shortcut_mask)
        bm25_scores_all: Optional[np.ndarray] = None
        if self.use_bm25 and self.bm25_searcher.bm25 is not None and needs_full_idx.size > 0:
            non_shortcut_queries = [questions[int(idx)] for idx in needs_full_idx]
            expanded_queries = [self.entity_expander.expand(q) for q in non_shortcut_queries]
            bm25_scores_all = self.bm25_searcher.get_scores_batch(expanded_queries)

        # Map original query index to row in bm25_scores_all
        nf_row = {int(orig_i): row for row, orig_i in enumerate(needs_full_idx)}

        # 5. Synthetic questions search (for RRF fusion)
        sq_scores_all, sq_indices_all = self.sq_searcher.search(q_embs, pool_size)

        # Prepare list for retrieved chunks per question (for the generator/LLM)
        chunks_per_question: List[List[Dict[str, Any]]] = [[] for _ in questions]
        results: List[Dict[str, Any]] = [{} for _ in questions]

        for i, question in enumerate(questions):
            # Tier 1: Shortcut hits
            if shortcut_mask[i] and shortcut_results[i] is not None:
                results[i] = shortcut_results[i]
                continue

            # Tier 2: Fusion
            fused: Dict[int, float] = {}

            # A. Dense FAISS
            if vec_indices_all is not None:
                row_idx = vec_indices_all[i]
                row_scr = vec_scores_all[i]
                for rank in range(row_idx.shape[0]):
                    idx = int(row_idx[rank])
                    if idx < 0:
                        continue
                    s = max(0.0, min(1.0, float(row_scr[rank])))
                    fused[idx] = fused.get(idx, 0.0) + s / (rrf_k + rank)

            # B. BM25
            scores_row = None
            if self.use_bm25 and bm25_scores_all is not None and i in nf_row:
                scores_row = bm25_scores_all[nf_row[i]]
            elif self.use_bm25 and self.bm25_searcher.bm25 is not None:
                bm25_query = self.entity_expander.expand(question)
                scores_row = self.bm25_searcher.get_scores(bm25_query)

            if scores_row is not None:
                n_scores = scores_row.shape[0]
                k = min(pool_size, n_scores)
                if k < n_scores:
                    part = np.argpartition(scores_row, -k)[-k:]
                    top_bm25 = part[np.argsort(scores_row[part])[::-1]]
                else:
                    top_bm25 = np.argsort(scores_row)[::-1]
                    
                max_bm25 = float(scores_row[top_bm25[0]]) if len(top_bm25) > 0 and scores_row[top_bm25[0]] > 0 else 1.0
                bm_rank = 0
                for idx_np in top_bm25:
                    idx = int(idx_np)
                    s = float(scores_row[idx])
                    if s <= 0:
                        break
                    normalised = s / max_bm25
                    fused[idx] = fused.get(idx, 0.0) + normalised / (rrf_k + bm_rank)
                    bm_rank += 1

            # C. Synthetic Questions FAISS
            if sq_indices_all is not None:
                seen_chunks: Set[int] = set()
                sq_rank_i = 0
                row_idx = sq_indices_all[i]
                row_scr = sq_scores_all[i]
                for rank_idx in range(row_idx.shape[0]):
                    sq_idx = int(row_idx[rank_idx])
                    if sq_idx < 0 or sq_idx >= len(self.sq_searcher.sq_chunk_idx):
                        continue
                    chunk_idx = self.sq_searcher.sq_chunk_idx[sq_idx]
                    if chunk_idx in seen_chunks:
                        continue
                    seen_chunks.add(chunk_idx)
                    s = max(0.0, min(1.0, float(row_scr[rank_idx])))
                    fused[chunk_idx] = fused.get(chunk_idx, 0.0) + s / (rrf_k + sq_rank_i)
                    sq_rank_i += 1

            # Filter by harness document IDs (if populated)
            if self.harness_doc_ids:
                fused = {
                    idx: s
                    for idx, s in fused.items()
                    if 0 <= idx < len(self.chunks)
                    and self.chunks[idx]["doc_id"] in self.harness_doc_ids
                }

            # Top RRF retrieved chunks
            top_n = max(self.answer_top_k, self.doc_top_k * 4)
            ranked = sorted(fused.items(), key=lambda x: x[1], reverse=True)[:top_n]
            top_chunks = [self.chunks[idx] for idx, _ in ranked if 0 <= idx < len(self.chunks)]

            # D. Rerank top retrieved chunks if cross-encoder is available
            if self.reranker and self.reranker.model is not None and top_chunks:
                # We rerank top candidates BEFORE slicing down to answer_top_k
                prerank_n = max(self.answer_top_k * 2, 20)
                candidates = [{"text": c["text"], "doc_id": c["doc_id"], "chunk_id": c.get("chunk_id")} for c in top_chunks[:prerank_n]]
                reranked_candidates = self.reranker.rerank(question, candidates)
                # Map back to matching top_chunks objects preserving reference
                chunk_map = {c["text"]: c for c in top_chunks}
                top_chunks = [chunk_map[rc["text"]] for rc in reranked_candidates if rc["text"] in chunk_map]

            chunks_per_question[i] = top_chunks[:self.answer_top_k]
            doc_ids = get_top_unique_doc_ids(top_chunks, n=self.doc_top_k)

            results[i] = {
                "documents": doc_ids,
                "chunks": top_chunks[:self.answer_top_k]  # Keep references for LLM generation
            }

        # 6. LLM-Based Generation (if enabled)
        # Find which indexes require generation (those that did not shortcut)
        gen_indices = [idx for idx in range(len(questions)) if not shortcut_mask[idx]]
        if gen_indices and use_generator and self.generator and self.generator.model is not None:
            gen_questions = [questions[idx] for idx in gen_indices]
            gen_chunks = [chunks_per_question[idx] for idx in gen_indices]
            
            logger.info(f"Generating LLM answers for {len(gen_indices)} queries...")
            generated_answers = self.generator.generate_batch(gen_questions, gen_chunks, self.enriched_metadata)
            
            for gen_idx, orig_idx in enumerate(gen_indices):
                results[orig_idx]["answer"] = generated_answers[gen_idx]
        else:
            # Extractive fallback focused answer building
            for idx in gen_indices:
                top_chunks = results[idx].get("chunks", [])
                results[idx]["answer"] = build_focused_answer(questions[idx], top_chunks)

        # Cleanup internal references before returning
        for res in results:
            if "chunks" in res:
                del res["chunks"]

        return results

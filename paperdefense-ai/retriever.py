"""
retriever.py — Modular Multi-Paper Hybrid RAG Pipeline for PaperDefense AI.

Pipeline:
  PDF Ingestion -> Overlapping Page-Aware Chunking ->
  BM25 (Lexical) + FAISS Cosine Similarity (Dense) ->
  Weighted Reciprocal Rank Fusion (RRF) ->
  Cross-Encoder Reranking -> Refusal Gate
"""

from __future__ import annotations

import os
import time
from typing import Dict, List, Optional, Tuple

import faiss
import numpy as np
from pypdf import PdfReader
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder, SentenceTransformer


def chunk_pdf_pages(
    pdf_path: str,
    source_name: Optional[str] = None,
    chunk_words: int = 150,
    overlap_words: int = 30,
    start_id: int = 0,
) -> List[Dict]:
    """Extract text page-by-page from a PDF into overlapping metadata-rich chunks."""
    reader = PdfReader(pdf_path)
    name = source_name or os.path.basename(pdf_path)
    step = max(1, chunk_words - overlap_words)
    chunks: List[Dict] = []

    for page_num, page in enumerate(reader.pages, start=1):
        words = (page.extract_text() or "").split()
        for start in range(0, len(words), step):
            piece = " ".join(words[start : start + chunk_words])
            if len(piece) > 60:
                chunks.append(
                    {
                        "chunk_id": start_id + len(chunks),
                        "source": name,
                        "page": page_num,
                        "text": piece,
                    }
                )
    return chunks


def weighted_rrf(
    bm25_ids: List[int],
    dense_ids: List[int],
    w_dense: float = 0.7,
    w_bm25: float = 0.3,
    k: int = 60,
    top_n: int = 10,
) -> List[int]:
    """Merge lexical and dense rankings using weighted Reciprocal Rank Fusion."""
    fused: Dict[int, float] = {}
    for rank, doc_id in enumerate(dense_ids, start=1):
        fused[doc_id] = fused.get(doc_id, 0.0) + w_dense / (k + rank)
    for rank, doc_id in enumerate(bm25_ids, start=1):
        fused[doc_id] = fused.get(doc_id, 0.0) + w_bm25 / (k + rank)
    ranked = sorted(fused.items(), key=lambda x: x[1], reverse=True)
    return [doc_id for doc_id, _ in ranked[:top_n]]


class HybridRAGPipeline:
    """Multi-paper Hybrid RAG engine with Cross-Encoder reranking and refusal gate."""

    def __init__(
        self,
        embed_model: str = "all-MiniLM-L6-v2",
        rerank_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
    ) -> None:
        self.embedder = SentenceTransformer(embed_model)
        self.reranker = CrossEncoder(rerank_model)
        self.chunks: List[Dict] = []
        self.sources: List[str] = []
        self.bm25: Optional[BM25Okapi] = None
        self.index: Optional[faiss.IndexFlatIP] = None

    def index_pdfs(
        self,
        pdf_paths: List[str],
        chunk_words: int = 150,
        overlap_words: int = 30,
    ) -> int:
        """Index one or more PDF files into BM25 and FAISS."""
        all_chunks: List[Dict] = []
        names: List[str] = []

        for path in pdf_paths:
            name = os.path.basename(path)
            names.append(name)
            parsed = chunk_pdf_pages(
                path,
                source_name=name,
                chunk_words=chunk_words,
                overlap_words=overlap_words,
                start_id=len(all_chunks),
            )
            all_chunks.extend(parsed)

        if not all_chunks:
            raise ValueError("No readable text extracted from the provided PDF(s).")

        texts = [c["text"] for c in all_chunks]
        embs = self.embedder.encode(
            texts, normalize_embeddings=True, show_progress_bar=False
        ).astype("float32")

        index = faiss.IndexFlatIP(embs.shape[1])
        index.add(embs)

        self.chunks = all_chunks
        self.sources = names
        self.index = index
        self.bm25 = BM25Okapi([t.lower().split() for t in texts])
        return len(all_chunks)

    def retrieve_bm25(self, query: str, top_n: int = 10) -> List[int]:
        if self.bm25 is None:
            raise RuntimeError("Index is empty. Call index_pdfs() first.")
        scores = self.bm25.get_scores(query.lower().split())
        return np.argsort(scores)[::-1][:top_n].tolist()

    def retrieve_dense(self, query: str, top_n: int = 10) -> List[int]:
        if self.index is None:
            raise RuntimeError("Index is empty. Call index_pdfs() first.")
        q_vec = self.embedder.encode([query], normalize_embeddings=True).astype("float32")
        _, indices = self.index.search(q_vec, top_n)
        return indices[0].tolist()

    def retrieve_hybrid(
        self,
        query: str,
        top_n: int = 10,
        w_dense: float = 0.7,
        w_bm25: float = 0.3,
    ) -> List[int]:
        bm = self.retrieve_bm25(query, top_n=max(10, top_n))
        dn = self.retrieve_dense(query, top_n=max(10, top_n))
        return weighted_rrf(bm, dn, w_dense=w_dense, w_bm25=w_bm25, top_n=top_n)

    def query(
        self,
        question: str,
        top_k: int = 3,
        refusal_threshold: float = -2.0,
        w_dense: float = 0.7,
        w_bm25: float = 0.3,
    ) -> Tuple[bool, List[Tuple[Dict, float]], float]:
        """
        Run full Hybrid RRF -> Cross-Encoder Rerank -> Refusal Gate query.

        Returns:
            (is_grounded, [(chunk_dict, rerank_score), ...], latency_ms)
        """
        t0 = time.perf_counter()
        cands = self.retrieve_hybrid(question, top_n=10, w_dense=w_dense, w_bm25=w_bm25)
        pairs = [[question, self.chunks[cid]["text"]] for cid in cands]
        ce_scores = self.reranker.predict(pairs)
        ranked = sorted(zip(cands, ce_scores), key=lambda x: x[1], reverse=True)[:top_k]
        latency_ms = (time.perf_counter() - t0) * 1000.0

        best_score = float(ranked[0][1])
        is_grounded = best_score >= refusal_threshold
        results = [(self.chunks[cid], float(score)) for cid, score in ranked]
        return is_grounded, results, latency_ms

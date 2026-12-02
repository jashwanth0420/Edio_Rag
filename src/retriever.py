"""Hybrid RAG retriever: FAISS (BGE embeddings) + BM25 + CrossEncoder reranker."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

import faiss
import numpy as np
from fastembed import TextEmbedding
from fastembed.rerank.cross_encoder import TextCrossEncoder
from rank_bm25 import BM25Okapi

from src.config import (
    BM25_CANDIDATES,
    CHUNKS_PATH,
    EMBEDDING_MODEL,
    EMBEDDINGS_PATH,
    FAISS_INDEX_PATH,
    FINAL_TOP_K,
    META_SECTION_PENALTY,
    RERANK_BLEND_ALPHA,
    RERANK_CANDIDATES,
    RERANKER_MODEL,
    RRF_BM25_WEIGHT,
    RRF_K,
    RRF_VECTOR_WEIGHT,
    TOC_DEMOTION_PENALTY,
    VECTOR_CANDIDATES,
)

TOKEN_RE = re.compile(r"[a-z0-9]+(?:[._-][a-z0-9]+)*")
MULTI_SEC_RE = re.compile(r"\b\d+\.\d+\s+[A-Z]")


def tokenize(text: str) -> list[str]:
    """Tokenize text while preserving electronics terms and symbols."""
    return TOKEN_RE.findall(text.lower())


def _is_toc_chunk(chunk: dict) -> bool:
    """Detect Table-of-Contents or index-like chunks that list headings rather than explain."""
    txt = chunk["text"]
    if ". ." in txt or "table of contents" in chunk["section"].lower():
        return True
    return len(MULTI_SEC_RE.findall(txt)) >= 3


def _minmax_norm(values: np.ndarray) -> np.ndarray:
    """Min-max normalize a 1D array into [0, 1]."""
    rng = float(values.max() - values.min())
    if rng <= 1e-9:
        return np.zeros_like(values, dtype=np.float32)
    return ((values - values.min()) / rng).astype(np.float32)


@dataclass
class RetrievedChunk:
    """A retrieved textbook chunk with ranking metadata."""

    chunk_id: str
    document: str
    short_title: str
    filename: str
    page: int
    section: str
    text: str
    score: float
    vector_rank: int | None = None
    bm25_rank: int | None = None
    rrf_score: float | None = None
    rerank_score: float | None = None


class HybridRetriever:
    """Combines dense BGE vector search (FAISS), BM25, RRF, and CrossEncoder reranking."""

    def __init__(
        self,
        chunks_path: Path = CHUNKS_PATH,
        index_path: Path = FAISS_INDEX_PATH,
        embeddings_path: Path = EMBEDDINGS_PATH,
        use_reranker: bool = True,
    ) -> None:
        self.chunks_path = chunks_path
        self.index_path = index_path
        self.embeddings_path = embeddings_path
        self.chunks = self._load_chunks()

        self.embed_model = TextEmbedding(model_name=EMBEDDING_MODEL)
        self.index, self.embeddings = self._load_or_build_faiss()

        corpus_tokens = [
            tokenize(f"{c['section']} {c['text']}") for c in self.chunks
        ]
        self.bm25 = BM25Okapi(corpus_tokens)

        self.reranker = (
            TextCrossEncoder(model_name=RERANKER_MODEL) if use_reranker else None
        )

    def _load_chunks(self) -> list[dict]:
        if not self.chunks_path.exists():
            raise FileNotFoundError(
                f"Chunks file not found at {self.chunks_path}. Run `python -m src.ingest` first."
            )
        chunks: list[dict] = []
        with self.chunks_path.open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    chunks.append(json.loads(line))
        return chunks

    def _load_or_build_faiss(self) -> tuple[faiss.Index, np.ndarray]:
        if self.index_path.exists() and self.embeddings_path.exists():
            index = faiss.read_index(str(self.index_path))
            embeddings = np.load(self.embeddings_path)
            if index.ntotal == len(self.chunks):
                return index, embeddings

        texts = [f"{c['section']}: {c['text']}" for c in self.chunks]
        vecs = list(self.embed_model.embed(texts, batch_size=64))
        embeddings = np.asarray(vecs, dtype=np.float32)
        faiss.normalize_L2(embeddings)

        index = faiss.IndexFlatIP(embeddings.shape[1])
        index.add(embeddings)

        self.index_path.parent.mkdir(parents=True, exist_ok=True)
        faiss.write_index(index, str(self.index_path))
        np.save(self.embeddings_path, embeddings)
        return index, embeddings

    def _make_result(
        self,
        idx: int,
        score: float,
        vector_rank: int | None = None,
        bm25_rank: int | None = None,
        rrf_score: float | None = None,
        rerank_score: float | None = None,
    ) -> RetrievedChunk:
        c = self.chunks[idx]
        return RetrievedChunk(
            chunk_id=c["chunk_id"],
            document=c["document"],
            short_title=c["short_title"],
            filename=c["filename"],
            page=c["page"],
            section=c["section"],
            text=c["text"],
            score=float(score),
            vector_rank=vector_rank,
            bm25_rank=bm25_rank,
            rrf_score=rrf_score,
            rerank_score=rerank_score,
        )

    def _vector_candidates(self, query: str, top_n: int) -> list[tuple[int, float]]:
        q_vec = np.asarray(list(self.embed_model.query_embed(query)), dtype=np.float32)
        faiss.normalize_L2(q_vec)
        scores, indices = self.index.search(q_vec, top_n)
        return [
            (int(idx), float(sc))
            for idx, sc in zip(indices[0], scores[0])
            if idx >= 0
        ]

    def _bm25_candidates(self, query: str, top_n: int) -> list[tuple[int, float]]:
        tokens = tokenize(query)
        if not tokens:
            return []
        scores = self.bm25.get_scores(tokens)
        top_indices = np.argsort(scores)[::-1][:top_n]
        return [(int(idx), float(scores[idx])) for idx in top_indices if scores[idx] > 0]

    def search_vector_only(self, query: str, top_k: int = FINAL_TOP_K) -> list[RetrievedChunk]:
        """Baseline retrieval: dense vector search only."""
        candidates = self._vector_candidates(query, top_k)
        return [
            self._make_result(idx, score, vector_rank=rank + 1)
            for rank, (idx, score) in enumerate(candidates)
        ]

    def search_hybrid(
        self,
        query: str,
        top_k: int = FINAL_TOP_K,
        vector_n: int = VECTOR_CANDIDATES,
        bm25_n: int = BM25_CANDIDATES,
        rerank_n: int = RERANK_CANDIDATES,
        use_reranker: bool = True,
    ) -> list[RetrievedChunk]:
        """Hybrid search: Vector + BM25 fused with RRF, then CrossEncoder reranked."""
        vec_hits = self._vector_candidates(query, vector_n)
        bm25_hits = self._bm25_candidates(query, bm25_n)

        vec_rank_map = {idx: rank + 1 for rank, (idx, _) in enumerate(vec_hits)}
        bm25_rank_map = {idx: rank + 1 for rank, (idx, _) in enumerate(bm25_hits)}

        # Weighted Reciprocal Rank Fusion (RRF)
        rrf_scores: dict[int, float] = {}
        for idx, rank in vec_rank_map.items():
            rrf_scores[idx] = rrf_scores.get(idx, 0.0) + RRF_VECTOR_WEIGHT / (RRF_K + rank)
        for idx, rank in bm25_rank_map.items():
            rrf_scores[idx] = rrf_scores.get(idx, 0.0) + RRF_BM25_WEIGHT / (RRF_K + rank)

        fused_indices = sorted(
            rrf_scores.keys(), key=lambda idx: rrf_scores[idx], reverse=True
        )[:rerank_n]

        if not fused_indices:
            return []

        if use_reranker and self.reranker is not None:
            docs = [
                f"{self.chunks[idx]['section']}: {self.chunks[idx]['text']}"
                for idx in fused_indices
            ]
            rerank_raw = np.asarray(
                list(self.reranker.rerank(query, docs, batch_size=4)), dtype=np.float32
            )
            rrf_raw = np.asarray([rrf_scores[idx] for idx in fused_indices], dtype=np.float32)

            blended = RERANK_BLEND_ALPHA * _minmax_norm(rerank_raw) + (
                1.0 - RERANK_BLEND_ALPHA
            ) * _minmax_norm(rrf_raw)

            # Demote TOC / Summary / Exercise chunks so primary explanatory sections rank higher
            for pos, idx in enumerate(fused_indices):
                ch = self.chunks[idx]
                sec_low = ch["section"].lower()
                if _is_toc_chunk(ch):
                    blended[pos] -= TOC_DEMOTION_PENALTY
                elif any(k in sec_low for k in ("review questions", "exercises", "summary")):
                    blended[pos] -= META_SECTION_PENALTY

            order = np.argsort(blended)[::-1][:top_k]
            return [
                self._make_result(
                    fused_indices[pos],
                    score=float(blended[pos]),
                    vector_rank=vec_rank_map.get(fused_indices[pos]),
                    bm25_rank=bm25_rank_map.get(fused_indices[pos]),
                    rrf_score=rrf_scores[fused_indices[pos]],
                    rerank_score=float(rerank_raw[pos]),
                )
                for pos in order
            ]

        return [
            self._make_result(
                idx,
                score=rrf_scores[idx],
                vector_rank=vec_rank_map.get(idx),
                bm25_rank=bm25_rank_map.get(idx),
                rrf_score=rrf_scores[idx],
            )
            for idx in fused_indices[:top_k]
        ]

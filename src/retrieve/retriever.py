"""Stage 6 - Hybrid retriever.

Runs dense (FAISS) and sparse (BM25) retrieval, fuses their rankings with
Reciprocal Rank Fusion, applies an optional metadata filter, and returns the
top-N enriched chunks.

RRF is scale-free: it ignores the (incomparable) raw scores and combines rank
positions as sum(1 / (k + rank)) across both lists. A chunk ranked highly by
both retrievers accumulates from both and rises to the top.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

import config
from src.ingest.build import load_chunk_records
from src.ingest.embedder import Embedder
from src.ingest.loader import Chunk
from src.index.keyword_store import KeywordStore
from src.index.vector_store import VectorStore


@dataclass
class RetrievedChunk:
    chunk: Chunk
    score: float                 # fused RRF score
    dense_rank: int | None       # 1-based rank in dense list (None if absent)
    sparse_rank: int | None      # 1-based rank in sparse list (None if absent)
    rerank_score: float | None = None   # cross-encoder score (if reranked)


def _rrf(rankings: list[list[tuple[int, float]]], k: int) -> dict[int, float]:
    """Fuse ranked lists of (row_index, score) into {row_index: rrf_score}."""
    fused: dict[int, float] = defaultdict(float)
    for ranking in rankings:
        for rank, (idx, _score) in enumerate(ranking, start=1):
            fused[idx] += 1.0 / (k + rank)
    return fused


def _passes(chunk: Chunk, filters: dict[str, str]) -> bool:
    """Case-insensitive substring match of each filter against chunk metadata.

    Supported keys: jurisdiction, authority, collection. e.g.
    {"jurisdiction": "European Union"} or {"collection": "federal"}.
    """
    meta = chunk.metadata
    for key, want in filters.items():
        want = want.lower()
        field = "collections" if key == "collection" else key
        if want not in str(meta.get(field, "")).lower():
            return False
    return True


class Retriever:
    def __init__(self, vector_store: VectorStore, keyword_store: KeywordStore,
                 embedder: Embedder, chunks: list[Chunk]):
        self.vector_store = vector_store
        self.keyword_store = keyword_store
        self.embedder = embedder
        self.chunks = chunks
        self._reranker = None   # loaded lazily on first reranked query

    @property
    def reranker(self):
        if self._reranker is None:
            from src.retrieve.reranker import Reranker
            self._reranker = Reranker()
        return self._reranker

    @classmethod
    def load(cls) -> "Retriever":
        return cls(
            VectorStore.load(config.FAISS_PATH),
            KeywordStore.load(config.BM25_PATH),
            Embedder(),
            load_chunk_records(),
        )

    def retrieve(self, query: str, top_n: int = config.FINAL_TOP_N,
                 filters: dict[str, str] | None = None,
                 use_reranker: bool | None = None) -> list[RetrievedChunk]:
        use_reranker = config.USE_RERANKER if use_reranker is None else use_reranker

        # When filtering, cast a wide net so the filter isn't starved by the
        # initial top-k cut - post-retrieval filtering can only keep what was
        # fetched. Exact search over ~7k vectors makes this essentially free.
        dense_k, sparse_k = config.DENSE_K, config.SPARSE_K
        if filters:
            dense_k = sparse_k = len(self.chunks)

        dense = self.vector_store.search(self.embedder.embed_query(query), dense_k)
        sparse = self.keyword_store.search(query, sparse_k)

        fused = _rrf([dense, sparse], config.RRF_K)
        dense_rank = {idx: r for r, (idx, _) in enumerate(dense, start=1)}
        sparse_rank = {idx: r for r, (idx, _) in enumerate(sparse, start=1)}

        # With reranking we keep a larger candidate pool for the cross-encoder to
        # re-score; without it we just take the fused top_n directly.
        pool_size = config.RERANK_CANDIDATES if use_reranker else top_n
        results: list[RetrievedChunk] = []
        for idx, score in sorted(fused.items(), key=lambda x: x[1], reverse=True):
            chunk = self.chunks[idx]
            if filters and not _passes(chunk, filters):
                continue
            results.append(RetrievedChunk(
                chunk=chunk, score=score,
                dense_rank=dense_rank.get(idx), sparse_rank=sparse_rank.get(idx),
            ))
            if len(results) >= pool_size:
                break

        if use_reranker:
            results = self.reranker.rerank(query, results, top_n)
        return results


if __name__ == "__main__":
    import sys

    q = sys.argv[1] if len(sys.argv) > 1 else \
        "What obligations apply to high-risk AI systems?"
    r = Retriever.load()
    print(f"query: {q}\n")
    for i, rc in enumerate(r.retrieve(q), start=1):
        m = rc.chunk.metadata
        print(f"#{i}  rrf={rc.score:.4f}  dense={rc.dense_rank} sparse={rc.sparse_rank}")
        print(f"    {m.get('official_name','(no doc)')[:80]}  [{m.get('jurisdiction','')}]")
        print(f"    {rc.chunk.text[:140].strip()!r}\n")

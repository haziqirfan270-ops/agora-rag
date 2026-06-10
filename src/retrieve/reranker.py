"""Stage 9b - Cross-encoder reranker.

Re-scores a small candidate set by reading (query, chunk) together, which is far
more accurate than the bi-encoder's separate-encoding similarity. Too slow for
the whole corpus, so it only runs over the fused hybrid candidates.
"""

from __future__ import annotations

from sentence_transformers import CrossEncoder

import config
from src.retrieve.retriever import RetrievedChunk


class Reranker:
    def __init__(self, model_name: str = config.RERANK_MODEL):
        self.model = CrossEncoder(model_name)

    def rerank(self, query: str, results: list[RetrievedChunk],
               top_n: int) -> list[RetrievedChunk]:
        if not results:
            return results
        pairs = [(query, rc.chunk.text) for rc in results]
        scores = self.model.predict(pairs)
        for rc, score in zip(results, scores):
            rc.rerank_score = float(score)
        return sorted(results, key=lambda rc: rc.rerank_score, reverse=True)[:top_n]

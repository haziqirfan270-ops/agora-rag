"""Stage 4b - Vector store (FAISS).

A thin wrapper over a FAISS IndexFlatIP. "Flat" stores every vector and does an
exact brute-force search; "IP" = inner product, which on our unit-normalised
vectors equals cosine similarity. At ~7k vectors exact search is sub-millisecond,
so there is no reason to trade accuracy for an approximate index (HNSW/IVF).

Row order is the contract: vector at row i corresponds to chunk i in the parallel
chunks.jsonl file, so a search result's row index looks the chunk straight up.
"""

from __future__ import annotations

from pathlib import Path

import faiss
import numpy as np


class VectorStore:
    def __init__(self, index: "faiss.Index"):
        self.index = index

    @classmethod
    def build(cls, vectors: np.ndarray) -> "VectorStore":
        dim = vectors.shape[1]
        index = faiss.IndexFlatIP(dim)
        index.add(vectors)
        return cls(index)

    def search(self, query_vec: np.ndarray, k: int) -> list[tuple[int, float]]:
        """Return [(row_index, similarity)] for the top-k nearest chunks."""
        scores, idxs = self.index.search(query_vec.reshape(1, -1), k)
        return [(int(i), float(s)) for i, s in zip(idxs[0], scores[0]) if i != -1]

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(path))

    @classmethod
    def load(cls, path: Path) -> "VectorStore":
        return cls(faiss.read_index(str(path)))

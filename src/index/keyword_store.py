"""Stage 5 - Keyword store (BM25).

The sparse half of hybrid retrieval. BM25 ranks chunks by exact-term overlap with
the query, weighting rare terms higher and normalising for chunk length. It
catches what dense embeddings blur: statute numbers, acronyms, agency names, and
other precise strings (e.g. "Article 6", "GDPR", "SEC. 1531").

Tokenisation is intentionally simple - lowercase and split on non-word chars -
and is applied identically at index and query time, which is what matters for
surface-token matching.
"""

from __future__ import annotations

import pickle
import re
from pathlib import Path

from rank_bm25 import BM25Okapi

_TOKEN_RE = re.compile(r"\w+")


def tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


class KeywordStore:
    def __init__(self, bm25: BM25Okapi):
        self.bm25 = bm25

    @classmethod
    def build(cls, texts: list[str]) -> "KeywordStore":
        return cls(BM25Okapi([tokenize(t) for t in texts]))

    def search(self, query: str, k: int) -> list[tuple[int, float]]:
        """Return [(row_index, bm25_score)] for the top-k chunks by keyword match."""
        scores = self.bm25.get_scores(tokenize(query))
        top = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:k]
        return [(i, float(scores[i])) for i in top]

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as fh:
            pickle.dump(self.bm25, fh)

    @classmethod
    def load(cls, path: Path) -> "KeywordStore":
        with open(path, "rb") as fh:
            return cls(pickle.load(fh))

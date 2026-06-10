"""Stage 9 - Retrieval evaluation.

Measures retrieval quality on a hand-built question set, comparing the three
strategies (dense-only, sparse-only, hybrid) on the same queries so the value of
fusion is a measured result, not an assertion.

Metrics:
  Hit@k : fraction of questions with a relevant chunk in the top k (recall).
  MRR   : mean of 1/rank of the first relevant chunk (how high it ranks).

A chunk is "relevant" if it satisfies every condition for that question
(doc_contains / text_contains), as defined in questions.yaml.
"""

from __future__ import annotations

from pathlib import Path

import yaml

import config
from src.ingest.loader import Chunk
from src.retrieve.retriever import Retriever, _rrf

K_EVAL = 10
QUESTIONS_PATH = Path(__file__).resolve().parent / "questions.yaml"


def is_relevant(chunk: Chunk, expect: dict) -> bool:
    if "doc_contains" in expect:
        if expect["doc_contains"].lower() not in \
                str(chunk.metadata.get("official_name", "")).lower():
            return False
    if "text_contains" in expect:
        if expect["text_contains"].lower() not in chunk.text.lower():
            return False
    return True


def first_relevant_rank(indices: list[int], chunks: list[Chunk], expect: dict) -> int | None:
    """1-based rank of the first relevant chunk in a ranked index list."""
    for rank, idx in enumerate(indices, start=1):
        if is_relevant(chunks[idx], expect):
            return rank
    return None


def rankings_for(r: Retriever, question: str) -> dict[str, list[int]]:
    """Produce ranked chunk-index lists for each strategy on one question."""
    dense = r.vector_store.search(r.embedder.embed_query(question), config.DENSE_K)
    sparse = r.keyword_store.search(question, config.SPARSE_K)
    fused = _rrf([dense, sparse], config.RRF_K)
    hybrid = [i for i, _ in sorted(fused.items(), key=lambda x: x[1], reverse=True)]

    # hybrid+rerank: cross-encoder re-scores the top fused candidates.
    pool = hybrid[:config.RERANK_CANDIDATES]
    scores = r.reranker.model.predict([(question, r.chunks[i].text) for i in pool])
    reranked = [i for i, _ in sorted(zip(pool, scores), key=lambda x: x[1], reverse=True)]

    return {
        "dense": [i for i, _ in dense],
        "sparse": [i for i, _ in sparse],
        "hybrid": hybrid,
        "hybrid+rerank": reranked,
    }


def evaluate() -> None:
    questions = yaml.safe_load(QUESTIONS_PATH.read_text())
    r = Retriever.load()
    strategies = ["dense", "sparse", "hybrid", "hybrid+rerank"]
    hits5 = {s: 0 for s in strategies}
    hits10 = {s: 0 for s in strategies}
    rr = {s: 0.0 for s in strategies}

    for q in questions:
        question = q["question"]
        expect = {k: v for k, v in q.items() if k != "question"}
        ranks = rankings_for(r, question)
        for s in strategies:
            rank = first_relevant_rank(ranks[s][:K_EVAL], r.chunks, expect)
            if rank:
                rr[s] += 1.0 / rank
                if rank <= 5:
                    hits5[s] += 1
                if rank <= 10:
                    hits10[s] += 1

    n = len(questions)
    print(f"\nRetrieval eval over {n} questions (k={K_EVAL})\n")
    print(f"{'strategy':16} {'Hit@5':>8} {'Hit@10':>8} {'MRR':>8}")
    print("-" * 44)
    for s in strategies:
        print(f"{s:16} {hits5[s]/n:8.2f} {hits10[s]/n:8.2f} {rr[s]/n:8.3f}")
    print()


if __name__ == "__main__":
    evaluate()

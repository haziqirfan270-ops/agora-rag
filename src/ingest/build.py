"""Ingestion orchestration - builds and persists the indexes.

Pipeline: load CSVs -> enriched chunks -> sub-split -> embed (dense) + BM25
(sparse) -> persist three artifacts in data/index/:
  * chunks.jsonl   chunk text + metadata, one JSON object per line (row order =
                   the index row order, so row i in either index maps to line i)
  * vectors.faiss  the dense vector index
  * bm25.pkl       the sparse keyword index

Run once (or whenever the corpus / chunking changes); `query` just loads these.
"""

from __future__ import annotations

import json
from dataclasses import asdict

import config
from src.ingest.chunker import chunk_all
from src.ingest.embedder import Embedder
from src.ingest.loader import Chunk, load_chunks
from src.index.keyword_store import KeywordStore
from src.index.vector_store import VectorStore


def build_index() -> None:
    print("[build] loading + chunking corpus ...")
    chunks = chunk_all(load_chunks())
    texts = [c.text for c in chunks]
    print(f"[build] {len(chunks)} chunks ready")

    config.INDEX_DIR.mkdir(parents=True, exist_ok=True)

    # 1) Persist chunk records (the source of truth for text + metadata).
    with open(config.CHUNKS_PATH, "w", encoding="utf-8") as fh:
        for c in chunks:
            fh.write(json.dumps(asdict(c), ensure_ascii=False) + "\n")
    print(f"[build] wrote {config.CHUNKS_PATH.name}")

    # 2) Dense index.
    print("[build] embedding chunks (one-time) ...")
    vectors = Embedder().embed_documents(texts)
    VectorStore.build(vectors).save(config.FAISS_PATH)
    print(f"[build] wrote {config.FAISS_PATH.name}  ({vectors.shape[0]}x{vectors.shape[1]})")

    # 3) Sparse index.
    KeywordStore.build(texts).save(config.BM25_PATH)
    print(f"[build] wrote {config.BM25_PATH.name}")
    print("[build] done.")


def load_chunk_records() -> list[Chunk]:
    """Read persisted chunks back into Chunk objects (query-time, row order)."""
    with open(config.CHUNKS_PATH, encoding="utf-8") as fh:
        return [Chunk(**json.loads(line)) for line in fh]


if __name__ == "__main__":
    build_index()

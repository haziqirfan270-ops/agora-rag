"""Central configuration for the RAG system.

Every tunable knob lives here so behaviour can be changed in one place without
hunting through the code. Values can be overridden with environment variables
where that is useful (paths, the LLM provider, API keys).

The guiding idea: this file is the "control panel". The README's tuning section
maps one-to-one onto the constants below.
"""

from __future__ import annotations

import os
from pathlib import Path

# --------------------------------------------------------------------------- #
# Paths
# --------------------------------------------------------------------------- #
# Repo root = the directory this file lives in.
PROJECT_ROOT = Path(__file__).resolve().parent

# Where the Agora corpus lives. Defaults to the sibling `agora/` folder next to
# the repo (i.e. .../ML Assessment/agora). Override with AGORA_DIR if you put it
# elsewhere. The dataset is NEVER committed to the repo (see .gitignore).
AGORA_DIR = Path(os.environ.get("AGORA_DIR", PROJECT_ROOT.parent / "agora"))

# The four source CSVs and the raw fulltext folder.
DOCUMENTS_CSV = AGORA_DIR / "documents.csv"
SEGMENTS_CSV = AGORA_DIR / "segments.csv"
AUTHORITIES_CSV = AGORA_DIR / "authorities.csv"
COLLECTIONS_CSV = AGORA_DIR / "collections.csv"
FULLTEXT_DIR = AGORA_DIR / "fulltext"

# Where we persist the built indexes so `query` doesn't re-ingest every time.
INDEX_DIR = PROJECT_ROOT / "data" / "index"
CHUNKS_PATH = INDEX_DIR / "chunks.jsonl"        # chunk text + metadata
FAISS_PATH = INDEX_DIR / "vectors.faiss"        # dense vector index
BM25_PATH = INDEX_DIR / "bm25.pkl"              # sparse keyword index

# --------------------------------------------------------------------------- #
# Chunking
# --------------------------------------------------------------------------- #
# The corpus ships pre-segmented into legal sections (median ~293 tokens). We
# reuse those segments as chunks and only SUB-SPLIT the oversized tail so a
# single 8k-token segment doesn't dominate or blow the context budget.
MAX_CHUNK_TOKENS = 800      # segments longer than this get sub-split
SUBSPLIT_TOKENS = 400       # target size of each sub-chunk
SUBSPLIT_OVERLAP = 60       # tokens shared between adjacent sub-chunks
# Rough token estimate without a tokenizer dependency: ~4 chars per token.
CHARS_PER_TOKEN = 4

# --------------------------------------------------------------------------- #
# Embeddings (local, via sentence-transformers)
# --------------------------------------------------------------------------- #
# bge-base is a strong open retrieval model that runs fine on CPU at this scale.
# Swap to "sentence-transformers/all-MiniLM-L6-v2" for a faster/smaller fallback.
EMBED_MODEL = os.environ.get("EMBED_MODEL", "BAAI/bge-base-en-v1.5")
EMBED_BATCH_SIZE = 32
EMBED_DEVICE = os.environ.get("EMBED_DEVICE", "cpu")   # "cuda"/"mps" if available
# bge models recommend prefixing the QUERY (not the documents) for best recall.
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

# --------------------------------------------------------------------------- #
# Retrieval (hybrid: dense + sparse, fused with RRF)
# --------------------------------------------------------------------------- #
DENSE_K = 20        # candidates pulled from the FAISS vector index
SPARSE_K = 20       # candidates pulled from the BM25 keyword index
RRF_K = 60          # Reciprocal Rank Fusion constant (standard default)
FINAL_TOP_N = 5     # chunks actually placed into the LLM context

# Reranking: re-score the fused candidates with a cross-encoder for precision.
# Retrieve cheaply (hybrid) -> rerank precisely (cross-encoder) -> keep top_n.
USE_RERANKER = os.environ.get("USE_RERANKER", "1") == "1"
RERANK_MODEL = os.environ.get("RERANK_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2")
RERANK_CANDIDATES = 20      # how many fused candidates the cross-encoder re-scores

# --------------------------------------------------------------------------- #
# Generation (LLM behind a swappable interface)
# --------------------------------------------------------------------------- #
LLM_PROVIDER = os.environ.get("LLM_PROVIDER", "local")   # local|anthropic|openai|echo
LLM_MODEL = os.environ.get("LLM_MODEL", "claude-3-5-sonnet-latest")
LLM_MAX_TOKENS = 512
LLM_TEMPERATURE = 0.0        # deterministic, factual answers for grounding
ANTHROPIC_API_KEY = os.environ.get("ANTHROPIC_API_KEY", "")
OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY", "")

# Local generation (free, no API key) via Hugging Face transformers.
LOCAL_MODEL = os.environ.get("LOCAL_MODEL", "Qwen/Qwen2.5-1.5B-Instruct")
LLM_DEVICE = os.environ.get("LLM_DEVICE", "auto")   # auto -> mps/cuda/cpu

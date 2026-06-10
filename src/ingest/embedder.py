"""Stage 4a - Embedder.

Wraps a local sentence-transformers model. Turns chunk text (and queries) into
dense vectors whose geometric closeness reflects semantic similarity.

Two model-specific details, both deliberate:
  * Vectors are L2-normalised, so cosine similarity == inner product. This lets
    the FAISS inner-product index do cosine search for free.
  * bge models expect a short instruction prefix on the QUERY only (not the
    documents). This asymmetry is part of how the model was trained.
"""

from __future__ import annotations

import numpy as np
from sentence_transformers import SentenceTransformer

import config


class Embedder:
    def __init__(self, model_name: str = config.EMBED_MODEL,
                 device: str = config.EMBED_DEVICE):
        self.model = SentenceTransformer(model_name, device=device)

    @property
    def dim(self) -> int:
        # Method was renamed across sentence-transformers versions.
        get_dim = getattr(self.model, "get_embedding_dimension", None) \
            or self.model.get_sentence_embedding_dimension
        return get_dim()

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        """Embed chunk texts. Returns float32 [n, dim], unit-normalised."""
        return self.model.encode(
            texts,
            batch_size=config.EMBED_BATCH_SIZE,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=True,
        ).astype("float32")

    def embed_query(self, text: str) -> np.ndarray:
        """Embed a single query, with the bge search prefix. Returns [dim]."""
        return self.model.encode(
            [config.QUERY_PREFIX + text],
            normalize_embeddings=True,
            convert_to_numpy=True,
        ).astype("float32")[0]

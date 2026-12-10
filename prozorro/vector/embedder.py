"""Embedding model wrapper, shared by the ETL (passages) and retrieval (queries).

Reusing the exact same class for both sides matters: retrieval quality depends
on query and passage embeddings coming from the identical model and prefix
convention.
"""

import logging

from prozorro.config import EMBEDDING_MODEL

logger = logging.getLogger(__name__)


class Embedder:
    """Wraps a sentence-transformers model with e5-style prefix handling.

    e5 models (multilingual-e5-*) are trained with 'query: ' / 'passage: '
    prefixes and retrieve noticeably worse without them. mpnet-style models
    don't use prefixes at all — this handles both without special-casing
    call sites.
    """

    def __init__(self, model_name: str = EMBEDDING_MODEL):
        logger.info("Loading embedding model %s (first run downloads it)...", model_name)
        # Imported here, not at module top: sentence_transformers pulls in
        # torch (seconds of import time, GBs of RAM), and most importers of
        # this module (tests, the router, the CLI helpers) never embed.
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(model_name)
        self.uses_e5_prefix = "e5" in model_name.lower()
        self.dim = self.model.get_sentence_embedding_dimension()
        logger.info("Model loaded, embedding dim = %d", self.dim)

    def embed_passages(self, texts: list[str], batch_size: int = 32) -> list[list[float]]:
        prefixed = [f"passage: {t}" for t in texts] if self.uses_e5_prefix else texts
        vecs = self.model.encode(
            prefixed, batch_size=batch_size, normalize_embeddings=True, show_progress_bar=True
        )
        return vecs.tolist()

    def embed_query(self, text: str) -> list[float]:
        prefixed = f"query: {text}" if self.uses_e5_prefix else text
        return self.model.encode([prefixed], normalize_embeddings=True)[0].tolist()


# --------------------------------------------------------------------------
# Pipeline

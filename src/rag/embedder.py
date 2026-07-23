"""
RAG Embedding Pipeline.

Provides embedding generation using sentence-transformers
(all-MiniLM-L6-v2 by default) for both indexing seed corpus
documents and querying with simulation error descriptions.
"""

from __future__ import annotations

import logging
from functools import lru_cache
from typing import List

logger = logging.getLogger(__name__)


class EmbeddingPipeline:
    """
    Generates embeddings for text using sentence-transformers.

    Uses the all-MiniLM-L6-v2 model by default — a compact (80MB)
    model that produces 384-dimensional embeddings, suitable for
    semantic similarity search of VLSI bug descriptions.
    """

    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        """
        Args:
            model_name: HuggingFace sentence-transformers model name.
        """
        self.model_name = model_name
        self._model = None

    @property
    def model(self):
        """Lazy-load the sentence-transformer model."""
        if self._model is None:
            try:
                from sentence_transformers import SentenceTransformer

                logger.info(f"Loading embedding model: {self.model_name}")
                self._model = SentenceTransformer(self.model_name)
                logger.info("Embedding model loaded")
            except ImportError:
                logger.error(
                    "sentence-transformers not installed. "
                    "Install with: pip install sentence-transformers"
                )
                raise
        return self._model

    def embed(self, texts: List[str]) -> List[List[float]]:
        """
        Generate embeddings for a list of texts.

        Args:
            texts: List of text strings to embed.

        Returns:
            List of embedding vectors (384-dimensional by default).
        """
        if not texts:
            return []

        embeddings = self.model.encode(texts, show_progress_bar=False)
        return embeddings.tolist()

    def embed_single(self, text: str) -> List[float]:
        """Generate an embedding for a single text string."""
        return self.embed([text])[0]


@lru_cache(maxsize=1)
def get_embedding_pipeline(model_name: str = "all-MiniLM-L6-v2") -> EmbeddingPipeline:
    """Return a cached singleton EmbeddingPipeline instance."""
    return EmbeddingPipeline(model_name=model_name)

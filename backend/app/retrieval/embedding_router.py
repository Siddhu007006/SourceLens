"""Embedding router - selects between Gemini and local FastEmbed based on config."""

import logging
from typing import List

import numpy as np

from app.core.config import settings

logger = logging.getLogger("app.embeddings_router")


def embed_documents(texts: List[str]) -> np.ndarray:
    """Route document embedding to configured provider."""
    if settings.use_local_embeddings:
        logger.debug("Using local embeddings for %d documents", len(texts))
        from app.retrieval import local_embeddings
        return local_embeddings.embed_documents(texts)
    else:
        logger.debug("Using Gemini embeddings for %d documents", len(texts))
        from app.retrieval import embeddings
        return embeddings.embed_documents(texts)


def embed_query(text: str) -> np.ndarray:
    """Route query embedding to configured provider."""
    if settings.use_local_embeddings:
        logger.debug("Using local embeddings for query")
        from app.retrieval import local_embeddings
        return local_embeddings.embed_query(text)
    else:
        logger.debug("Using Gemini embeddings for query")
        from app.retrieval import embeddings
        return embeddings.embed_query(text)


def embedding_dimension() -> int:
    """Get embedding dimension from configured provider."""
    if settings.use_local_embeddings:
        from app.retrieval import local_embeddings
        return local_embeddings.embedding_dimension()
    else:
        from app.retrieval import embeddings
        return embeddings.embedding_dimension()
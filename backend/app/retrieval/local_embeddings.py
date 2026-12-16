"""Local embedding generation using FastEmbed (BAAI/bge-small-en-v1.5).

Supports CPU and GPU (CUDA) acceleration with configurable execution providers.
384-dimensional vectors compatible with separate FAISS index.
"""

import logging
from typing import List, Optional

import numpy as np
from fastembed import TextEmbedding

from app.core.config import settings
from app.core.exceptions import EmbeddingError

logger = logging.getLogger("app.local_embeddings")

# Preload CUDA DLLs if onnxruntime-gpu is available
try:
    import onnxruntime as ort
    if hasattr(ort, 'preload_dlls'):
        ort.preload_dlls()
        logger.info("CUDA DLLs preloaded")
except Exception as e:
    logger.warning(f"DLL preload failed (non-fatal): {e}")

_MODEL: Optional[TextEmbedding] = None
_MODEL_NAME = "BAAI/bge-small-en-v1.5"
_DIMENSIONS = 384


def _get_execution_providers() -> List[str]:
    """Get ONNX Runtime execution providers based on configuration.

    Returns priority-ordered list: CUDA first if GPU enabled, then CPU fallback.
    Explicitly excludes TensorRT (runtime libraries not installed).
    """
    providers = []

    # Check config for GPU preference
    use_gpu = getattr(settings, 'use_gpu_embeddings', True)

    if use_gpu:
        # Only use CUDAExecutionProvider (not TensorRT)
        # TensorRT requires additional runtime libraries not installed
        providers.append('CUDAExecutionProvider')
        logger.info("GPU acceleration requested: CUDAExecutionProvider")

    # Always include CPU as fallback
    providers.append('CPUExecutionProvider')

    return providers


def _get_model() -> TextEmbedding:
    """Initialize FastEmbed model with optimized execution providers."""
    global _MODEL

    if _MODEL is None:
        providers = _get_execution_providers()
        logger.info("Loading FastEmbed model: %s", _MODEL_NAME)
        logger.info("Requested providers: %s", providers)

        try:
            # FastEmbed 0.9.1+ supports providers and threads parameters
            _MODEL = TextEmbedding(
                model_name=_MODEL_NAME,
                providers=providers,
                threads=6,  # Optimal: 6 threads (from CPU benchmarks)
            )
            logger.info("FastEmbed model loaded successfully")

            # Log actual initialized session providers
            # Path: TextEmbedding -> OnnxTextEmbedding -> InferenceSession
            try:
                if hasattr(_MODEL, 'model') and hasattr(_MODEL.model, 'model'):
                    session = _MODEL.model.model
                    if hasattr(session, 'get_providers'):
                        actual_providers = session.get_providers()
                        logger.info("Initialized session providers: %s", actual_providers)

                        # Check which provider is actually active (first in list)
                        if actual_providers:
                            primary_provider = actual_providers[0]
                            if primary_provider == 'CUDAExecutionProvider':
                                logger.info("✓ GPU acceleration ACTIVE (CUDA)")
                            elif primary_provider == 'CPUExecutionProvider':
                                logger.info("✓ CPU execution active (GPU unavailable or disabled)")
                            else:
                                logger.warning("Unexpected primary provider: %s", primary_provider)
                    else:
                        logger.warning("Cannot access session.get_providers()")
                else:
                    logger.warning("Cannot access ONNX InferenceSession")
            except Exception as e:
                logger.warning("Could not verify session providers: %s", e)

        except TypeError:
            # Fallback for older FastEmbed versions without providers parameter
            logger.warning("FastEmbed version does not support providers parameter, using defaults")
            _MODEL = TextEmbedding(model_name=_MODEL_NAME, threads=6)
            logger.info("FastEmbed model loaded (default providers)")
        except Exception as exc:
            logger.exception("Failed to load FastEmbed model")
            raise EmbeddingError(f"Failed to initialize FastEmbed: {exc}") from exc

    return _MODEL


def embed_documents(texts: List[str]) -> np.ndarray:
    """Generate embeddings for document chunks.

    Args:
        texts: List of text strings to embed

    Returns:
        numpy array of shape (len(texts), 384)

    Raises:
        EmbeddingError: If embedding generation fails
    """
    if not texts:
        return np.array([], dtype=np.float32).reshape(0, _DIMENSIONS)

    try:
        model = _get_model()

        # FastEmbed returns a generator of numpy arrays
        # Use optimized batch size (32 from GPU benchmarks)
        batch_size = getattr(settings, 'embedding_batch_size_local', 32)
        embeddings = list(model.embed(
            texts,
            batch_size=batch_size,
            parallel=None,
        ))

        if len(embeddings) != len(texts):
            raise EmbeddingError(
                f"Expected {len(texts)} embeddings, got {len(embeddings)}"
            )

        # Stack into single array
        vectors = np.stack(embeddings, axis=0).astype(np.float32)

        # Validate dimensions
        if vectors.shape[1] != _DIMENSIONS:
            raise EmbeddingError(
                f"Expected {_DIMENSIONS} dimensions, got {vectors.shape[1]}"
            )

        logger.info(
            "Generated local embeddings: count=%d, shape=%s",
            len(texts),
            vectors.shape,
        )

        return vectors

    except Exception as exc:
        logger.exception("Local embedding generation failed: input_count=%d", len(texts))

        if isinstance(exc, EmbeddingError):
            raise

        raise EmbeddingError(f"Failed to generate local embeddings: {exc}") from exc


def embed_query(text: str) -> np.ndarray:
    """Generate embedding for a single query.

    Args:
        text: Query string to embed

    Returns:
        numpy array of shape (384,)

    Raises:
        EmbeddingError: If embedding generation fails
    """
    vectors = embed_documents([text])
    return vectors[0]


def embedding_dimension() -> int:
    """Return the model embedding dimension (384)."""
    return _DIMENSIONS
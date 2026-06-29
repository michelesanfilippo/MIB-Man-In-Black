"""
Lazy-loading sentence embedding cache for conflict detection.

Uses `sentence-transformers` (optional dep: pip install mib-neuralyzer[embeddings]).
Falls back gracefully with ImportError if not installed.

The model (all-MiniLM-L6-v2, ~22 MB) is downloaded once and cached by
the sentence-transformers library under ~/.cache/torch/sentence_transformers.

LRU cache: maps content string → embedding numpy array.  Max 512 entries —
sufficient for a full DNA store pass with zero re-computation.
"""
from __future__ import annotations
from functools import lru_cache
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import numpy as np

_MODEL_NAME = "all-MiniLM-L6-v2"
_model = None  # lazy-loaded singleton


def _get_model():
    global _model
    if _model is None:
        try:
            from sentence_transformers import SentenceTransformer
            _model = SentenceTransformer(_MODEL_NAME)
        except ImportError:
            raise ImportError(
                "sentence-transformers is not installed. "
                "Run: pip install mib-neuralyzer[embeddings]"
            )
    return _model


@lru_cache(maxsize=512)
def embed(text: str):
    """
    Return the embedding for `text` as a numpy array.
    Result is cached — repeated calls for the same string are free.
    """
    model = _get_model()
    return model.encode(text, normalize_embeddings=True)


def cosine_similarity(a, b) -> float:
    """Cosine similarity between two normalised embeddings."""
    import numpy as np
    return float(np.dot(a, b))


def is_available() -> bool:
    """Return True if sentence-transformers is installed and loadable."""
    try:
        from sentence_transformers import SentenceTransformer  # noqa: F401
        return True
    except ImportError:
        return False

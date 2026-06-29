"""
Conflict detector — pluggable strategy interface.

Two implementations:
  HeuristicConflictDetector  — existing regex/token logic (always available)
  EmbeddingConflictDetector  — semantic similarity + negation flip (requires [embeddings])

Selection:
  - config.conflict_strategy = "embedding" → EmbeddingConflictDetector with
    automatic fallback to heuristic if sentence-transformers is not installed.
  - config.conflict_strategy = "heuristic"  → HeuristicConflictDetector always.

Both detectors expose the same interface:
    detector.conflicts(a: MemoryEntry, b: MemoryEntry) -> bool
"""
from __future__ import annotations
from typing import TYPE_CHECKING

from mib.config import load_config
from mib.conflict.embedder import is_available

# embed/cosine_similarity are imported at module level so they can be patched in tests.
# They raise ImportError if sentence-transformers is not installed.
try:
    from mib.conflict.embedder import embed, cosine_similarity
except ImportError:
    embed = None          # type: ignore[assignment]
    cosine_similarity = None  # type: ignore[assignment]

if TYPE_CHECKING:
    from mib.core.models import MemoryEntry


# ── Heuristic detector (original logic, extracted for reuse) ──────────────────

class HeuristicConflictDetector:
    """
    Token-level heuristic conflict detector.
    Wraps the existing _entries_conflict function from mib.memory.store.
    """

    def conflicts(self, a: "MemoryEntry", b: "MemoryEntry") -> bool:
        from mib.memory.store import _entries_conflict
        return _entries_conflict(a, b)


# ── Embedding detector ────────────────────────────────────────────────────────

# Cosine similarity threshold: entries above this are "about the same topic"
_SIM_THRESHOLD = 0.75

# Negation tokens — presence in one entry but not the other signals a flip
_NEGATION_TOKENS = frozenset({
    "not", "never", "no", "non", "mai", "senza", "without",
    "don't", "doesn't", "didn't", "cannot", "can't", "won't",
    "avoid", "stop", "remove", "disable", "deprecated",
})


class EmbeddingConflictDetector:
    """
    Semantic conflict detector.

    Two entries conflict when:
      1. Their cosine similarity ≥ _SIM_THRESHOLD  (they are about the same topic), AND
      2. One contains a negation token that the other does not  (negation flip), OR
         they belong to a known mutually-exclusive technology group.

    The embedding check replaces the fragile subject-overlap heuristic — it
    catches paraphrases, acronyms, and multi-word concepts the old tokeniser
    missed, while the negation check prevents over-flagging synonymous entries.
    """

    def conflicts(self, a: "MemoryEntry", b: "MemoryEntry") -> bool:
        # Skip if already flagged
        if any(c.id == b.id for c in a.conflicts_with):
            return False

        if embed is None or cosine_similarity is None:
            # sentence-transformers not installed — fall back to heuristic
            from mib.memory.store import _entries_conflict
            return _entries_conflict(a, b)

        try:
            sim = cosine_similarity(embed(a.content), embed(b.content))
        except ImportError:
            from mib.memory.store import _entries_conflict
            return _entries_conflict(a, b)
        if sim < _SIM_THRESHOLD:
            return False  # entries are about different topics — no conflict

        # Same topic — check for negation flip
        tokens_a = set(a.content.lower().split())
        tokens_b = set(b.content.lower().split())
        neg_a = bool(tokens_a & _NEGATION_TOKENS)
        neg_b = bool(tokens_b & _NEGATION_TOKENS)
        if neg_a != neg_b:
            return True

        # Same topic, no negation flip — check exclusive tech groups
        from mib.memory.store import _EXCLUSIVE_TECH_GROUPS, _tokenise
        t_a = _tokenise(a.content)
        t_b = _tokenise(b.content)
        for group in _EXCLUSIVE_TECH_GROUPS:
            hits_a = t_a & group
            hits_b = t_b & group
            if hits_a and hits_b and hits_a != hits_b:
                return True

        return False


# ── Factory ───────────────────────────────────────────────────────────────────

def get_detector() -> HeuristicConflictDetector | EmbeddingConflictDetector:
    """Return the configured conflict detector, falling back gracefully."""
    try:
        strategy = load_config().conflict_strategy
    except Exception:
        strategy = "heuristic"

    if strategy == "embedding":
        if is_available():
            return EmbeddingConflictDetector()
        # Log once that we're falling back
        try:
            from mib.utils.logging import log_error
            log_error("conflict_detector", "mib",
                      ImportError("sentence-transformers not installed; using heuristic fallback"))
        except Exception:
            pass

    return HeuristicConflictDetector()

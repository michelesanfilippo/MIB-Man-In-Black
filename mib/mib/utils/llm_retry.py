"""
Exponential backoff retry decorator for LLM API calls.

Retries on:
  - HTTP 429 (rate limit) — always retry
  - HTTP 5xx (server errors) — retry
  - Connection/timeout errors — retry

Usage:
    @llm_retry(max_attempts=3, base_delay=1.0)
    def call_llm(...):
        return client.messages.create(...)

Or inline:
    result = llm_retry_call(client.messages.create, max_attempts=3, **kwargs)
"""
from __future__ import annotations
import time
import functools
from typing import Callable, TypeVar

T = TypeVar("T")

# HTTP status codes that warrant a retry
_RETRYABLE_STATUS = {429, 500, 502, 503, 504}


def _is_retryable(exc: Exception) -> bool:
    """Return True if the exception looks like a transient API error."""
    msg = str(exc).lower()
    # Anthropic SDK raises APIStatusError / RateLimitError / APIConnectionError
    if any(kw in msg for kw in ("rate limit", "429", "overloaded", "timeout",
                                "connection", "502", "503", "504", "500")):
        return True
    # Check for status_code attribute (Anthropic SDK pattern)
    status = getattr(exc, "status_code", None)
    if status in _RETRYABLE_STATUS:
        return True
    return False


def llm_retry(max_attempts: int = 3, base_delay: float = 1.0):
    """
    Decorator that wraps a function with exponential backoff retry.
    Non-retryable exceptions propagate immediately.
    """
    def decorator(fn: Callable) -> Callable:
        @functools.wraps(fn)
        def wrapper(*args, **kwargs):
            last_exc: Exception | None = None
            for attempt in range(max_attempts):
                try:
                    return fn(*args, **kwargs)
                except Exception as exc:
                    if not _is_retryable(exc):
                        raise
                    last_exc = exc
                    if attempt < max_attempts - 1:
                        delay = base_delay * (2 ** attempt)
                        time.sleep(delay)
            raise last_exc  # type: ignore[misc]
        return wrapper
    return decorator


def llm_retry_call(fn: Callable, *args, max_attempts: int = 3,
                   base_delay: float = 1.0, **kwargs):
    """Inline version of the retry decorator for one-off calls."""
    return llm_retry(max_attempts=max_attempts, base_delay=base_delay)(fn)(*args, **kwargs)

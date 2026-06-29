"""
Regex-based redaction of sensitive patterns before writing to logs or LLMs.

Each pattern is intentionally specific. We accept some false negatives over
false positives — redacting innocent identifiers (UUIDs, branch names) would
silently corrupt user-visible content. Anything that genuinely needs to be
protected is also caught by the LLM-driven privacy filter in
``mib/extraction/extractor.py:_privacy_filter``.
"""
from __future__ import annotations
import re

# Each entry: (label, compiled pattern)
_PATTERNS: list[tuple[str, re.Pattern]] = [
    ("email",      re.compile(r"[a-zA-Z0-9._%+\-]+@[a-zA-Z0-9.\-]+\.[a-zA-Z]{2,}", re.I)),
    ("jwt",        re.compile(r"eyJ[A-Za-z0-9_\-]+\.[A-Za-z0-9_\-]+\.[A-Za-z0-9_\-]+")),
    ("aws_key",    re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b")),
    # AWS secret access keys are exactly 40 base64-ish chars. We anchor on the
    # standard env var name OR a "secret" keyword within 30 chars so we don't
    # flag every random 40-char string.
    ("aws_secret", re.compile(
        r"(?i)(?:aws[_-]?secret[_-]?access[_-]?key|aws.{0,30}secret)\s*[:=]?\s*"
        r"['\"]?([A-Za-z0-9/+=]{40})['\"]?"
    )),
    # Anthropic keys have a stable prefix and length (~95 chars). Lock the
    # tail length to avoid greedy false positives.
    ("anthropic_key", re.compile(r"sk-ant-[A-Za-z0-9\-_]{40,}")),
    # OpenAI project keys (`sk-proj-...`) and classic keys (`sk-...`). Require
    # 40+ chars to skip random `sk-` prefixed identifiers; the legacy keys are
    # 48 chars so 40 is a safe lower bound.
    ("openai_key", re.compile(r"\bsk-(?:proj-)?[A-Za-z0-9\-_]{40,}\b")),
    ("github_pat", re.compile(r"\bghp_[A-Za-z0-9]{36}\b")),
    ("slack_token", re.compile(r"\bxox[abprs]-[A-Za-z0-9\-]{10,}\b")),
    # Generic bearer-style header. Catches "Authorization: Bearer <token>".
    ("bearer_header", re.compile(
        r"(?i)\b(?:authorization\s*[:=]\s*)?bearer\s+[A-Za-z0-9\-_.=]{20,}\b"
    )),
]


def redact(text: str) -> str:
    """Replace all known sensitive patterns with [REDACTED:<type>]."""
    for label, pattern in _PATTERNS:
        text = pattern.sub(f"[REDACTED:{label}]", text)
    return text


def has_sensitive(text: str) -> bool:
    """Return True if text contains any sensitive pattern."""
    return any(p.search(text) for _, p in _PATTERNS)

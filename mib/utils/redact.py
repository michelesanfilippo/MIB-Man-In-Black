"""
Regex-based redaction of sensitive patterns before writing to logs or LLMs.
"""
from __future__ import annotations
import re

# Each entry: (label, compiled pattern)
_PATTERNS: list[tuple[str, re.Pattern]] = [
    ("email",      re.compile(r"[a-zA-Z0-9._%+\-]+@[a-zA-Z0-9.\-]+\.[a-zA-Z]{2,}", re.I)),
    ("jwt",        re.compile(r"eyJ[A-Za-z0-9_\-]+\.[A-Za-z0-9_\-]+\.[A-Za-z0-9_\-]+")),
    ("aws_key",    re.compile(r"AKIA[0-9A-Z]{16}")),
    ("aws_secret", re.compile(r"(?i)aws.{0,20}secret.{0,20}['\"][A-Za-z0-9/+=]{40}['\"]")),
    ("anthropic_key", re.compile(r"sk-ant-[A-Za-z0-9\-_]{20,}")),
    ("openai_key", re.compile(r"sk-[A-Za-z0-9]{20,}")),
    ("iban",       re.compile(r"\b[A-Z]{2}\d{2}[A-Z0-9]{4,30}\b")),
    ("cf_it",      re.compile(r"\b[A-Z]{6}\d{2}[A-EHLMPRST]\d{2}[A-Z]\d{3}[A-Z]\b", re.I)),
    ("private_ip", re.compile(
        r"\b(?:10\.\d{1,3}\.\d{1,3}\.\d{1,3}"
        r"|172\.(?:1[6-9]|2\d|3[01])\.\d{1,3}\.\d{1,3}"
        r"|192\.168\.\d{1,3}\.\d{1,3})\b"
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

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
    # IBAN — country (2) + check digits (2) + BBAN. We require a country
    # code that actually exists to cut down on random matches like
    # "DE12ABC..." that don't begin with a real ISO 3166-1 alpha-2.
    # The list is the set of IBAN-issuing countries.
    ("iban", re.compile(
        r"\b(?:AD|AE|AL|AT|AZ|BA|BE|BG|BH|BR|BY|CH|CR|CY|CZ|DE|DK|DO|EE|EG|ES"
        r"|FI|FO|FR|GB|GE|GI|GL|GR|GT|HR|HU|IE|IL|IQ|IS|IT|JO|KW|KZ|LB|LC|LI"
        r"|LT|LU|LV|MC|MD|ME|MK|MR|MT|MU|NL|NO|PK|PL|PS|PT|QA|RO|RS|SA|SC|SE"
        r"|SI|SK|SM|ST|SV|TL|TN|TR|UA|VA|VG|XK)"
        r"\d{2}[A-Z0-9]{11,30}\b"
    )),
    ("cf_it", re.compile(r"\b[A-Z]{6}\d{2}[A-EHLMPRST]\d{2}[A-Z]\d{3}[A-Z]\b", re.I)),
    ("private_ip", re.compile(
        r"\b(?:10\.\d{1,3}\.\d{1,3}\.\d{1,3}"
        r"|172\.(?:1[6-9]|2\d|3[01])\.\d{1,3}\.\d{1,3}"
        r"|192\.168\.\d{1,3}\.\d{1,3})\b"
    )),
    # Filesystem paths revealing the user's account name. Match the prefix
    # and the username segment; whatever follows is preserved so the path
    # context remains debuggable.
    ("home_path_win", re.compile(r"[A-Za-z]:\\Users\\[^\\\s'\"<>|*?]+")),
    ("home_path_unix", re.compile(r"/(?:Users|home)/[A-Za-z0-9_\-.]+")),
]


def redact(text: str) -> str:
    """Replace all known sensitive patterns with [REDACTED:<type>]."""
    for label, pattern in _PATTERNS:
        text = pattern.sub(f"[REDACTED:{label}]", text)
    return text


def has_sensitive(text: str) -> bool:
    """Return True if text contains any sensitive pattern."""
    return any(p.search(text) for _, p in _PATTERNS)

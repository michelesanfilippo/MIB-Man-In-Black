"""Tests for the regex pre-filter in mib/utils/redact.py.

Each pattern has at least one positive case (must be redacted) and one
negative case (must survive) so regex tightening regressions are caught.
"""
from __future__ import annotations

import pytest

from mib.utils.redact import redact, has_sensitive


# ── Positive cases ───────────────────────────────────────────────────────────

POSITIVE_CASES = [
    # label                input                                                   expected label in output
    ("email",              "Contact me at jane.doe+work@example.co.uk soon",       "email"),
    ("jwt",                "auth=eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxIn0.abcDEF-_xyz", "jwt"),
    ("aws_key",            "Using key AKIAIOSFODNN7EXAMPLE today",                 "aws_key"),
    ("aws_key_asia",       "Token ASIAIOSFODNN7EXAMPLE rotated",                  "aws_key"),
    ("aws_secret_env",     'AWS_SECRET_ACCESS_KEY=wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY', "aws_secret"),
    ("anthropic_key",      "sk-ant-api03-" + "A" * 90 + " is my key",             "anthropic_key"),
    ("openai_key",         "OPENAI_API_KEY=sk-" + "a" * 48,                       "openai_key"),
    ("openai_proj_key",    "key sk-proj-" + "b" * 50,                             "openai_key"),
    ("github_pat",         "token=ghp_" + "C" * 36,                               "github_pat"),
    ("slack_token",        "use xoxb-1234567890-abcdefghij as bot token",         "slack_token"),
    ("bearer_header",      "Authorization: Bearer abc123def456ghi789jkl012",      "bearer_header"),
    ("iban_de",            "IBAN: DE89370400440532013000 please",                  "iban"),
    ("iban_it",            "Send to IT60X0542811101000000123456 thanks",           "iban"),
    ("cf_it",              "Mio CF: RSSMRA85T10A562S, grazie",                    "cf_it"),
    ("private_ip_10",      "Server is at 10.0.5.42 right now",                    "private_ip"),
    ("private_ip_172",     "Reach 172.16.3.4 internally",                         "private_ip"),
    ("private_ip_192",     "192.168.1.100 is the router",                         "private_ip"),
    ("home_path_windows",  "trace at C:\\Users\\alice\\Documents\\app.py:42",     "home_path_win"),
    ("home_path_macos",    "config in /Users/bob/.config/app.yaml",               "home_path_unix"),
    ("home_path_linux",    "logs under /home/charlie/var/log",                    "home_path_unix"),
]


@pytest.mark.parametrize("name,text,label", POSITIVE_CASES,
                         ids=[c[0] for c in POSITIVE_CASES])
def test_positive_redaction(name, text, label):
    """Sensitive values are replaced with the [REDACTED:<label>] marker."""
    out = redact(text)
    assert f"[REDACTED:{label}]" in out, (
        f"Case {name!r} did not redact as {label!r}: {out!r}"
    )
    assert has_sensitive(text) is True


# ── Negative cases (must survive intact) ─────────────────────────────────────

NEGATIVE_CASES = [
    # Innocent strings that earlier loose regexes used to flag.
    ("not_an_iban_de_short", "Branch DE12abc is mine"),                     # too short, not 4+ BBAN digits
    ("not_an_iban_xx",       "ID XX12ABC34DEF45GH is internal"),            # XX is not an IBAN country
    ("uuid_short",           "id=550e8400-e29b-41d4-a716-446655440000"),    # UUID, not an IBAN
    ("not_openai_key",       "branch sk-feature-xyz needs review"),         # short sk- prefix
    ("public_ip",            "8.8.8.8 is the DNS server"),                  # public IP, not private
    ("not_jwt",              "ey-not-a-jwt-just-text"),                     # missing dots / wrong shape
    ("plain_word_bearer",    "she will bearer the cost"),                   # "bearer" without token
    ("forty_random_chars",   "checksum sha-" + "z" * 40),                   # 40 chars but no AWS context
    ("ssn_like_but_not_cf",  "id ABC123DEF456 is fine"),                    # 12 chars, wrong shape
    ("private_ip_lookalike", "version 10.0.5 of the app"),                  # missing 4th octet
]


@pytest.mark.parametrize("name,text", NEGATIVE_CASES,
                         ids=[c[0] for c in NEGATIVE_CASES])
def test_negative_no_redaction(name, text):
    """Innocuous strings must not be redacted by any pattern."""
    out = redact(text)
    assert "[REDACTED:" not in out, (
        f"Case {name!r} was wrongly redacted: {out!r}"
    )


# ── Cross-cutting behaviour ──────────────────────────────────────────────────

def test_multiple_patterns_in_one_string():
    text = (
        "User jane@acme.com used key AKIAIOSFODNN7EXAMPLE "
        "to reach 192.168.1.10 — token "
        "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxIn0.signaturepart_okOK"
    )
    out = redact(text)
    for marker in ("email", "aws_key", "private_ip", "jwt"):
        assert f"[REDACTED:{marker}]" in out


def test_has_sensitive_false_on_clean_text():
    assert has_sensitive("Hello, this is a plain sentence with no secrets.") is False


def test_redact_is_idempotent():
    text = "Email me at foo@bar.com"
    once = redact(text)
    twice = redact(once)
    assert once == twice

"""
Tests for Fase 3 — LLM efficiency:
  F3-I1: MibConfig load/save/get-model + mib config command
  F3-I3: regex privacy pre-filter in _strip_noise
  F3-I4: graceful fallback on LLM-down
  F3-I5: OllamaClient adapter interface
"""
from __future__ import annotations
import json
import os
import tempfile
from datetime import date
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
import yaml

from mib.config import MibConfig, load_config, reload_config, save_config, get_model, DEFAULT_MODEL
from mib.core.models import Event, MemoryType, SignalType
from mib.extraction.extractor import _strip_noise, _privacy_filter, extract_events
from mib.providers.ollama import OllamaClient, _Content, _Response
from mib.utils.llm_retry import llm_retry, _is_retryable
from tests.conftest import null_llm


# ── F3-I1: MibConfig ─────────────────────────────────────────────────────────

class TestMibConfig:

    def test_default_model(self):
        cfg = MibConfig()
        assert cfg.model == DEFAULT_MODEL

    def test_load_config_fallback_to_defaults(self, tmp_path):
        clean_env = {k: v for k, v in os.environ.items()
                     if k not in ("ANTHROPIC_API_KEY", "AWS_BEARER_TOKEN_BEDROCK",
                                  "ANTHROPIC_BEDROCK_BASE_URL")}
        with patch.dict(os.environ, clean_env, clear=True):
            cfg = reload_config(tmp_path / "nonexistent.yaml")
        assert cfg.model == DEFAULT_MODEL
        assert cfg.provider == "none"

    def test_load_config_reads_file(self, tmp_path):
        cfg_path = tmp_path / "config.yaml"
        cfg_path.write_text(yaml.dump({"model": "claude-opus-4-8", "provider": "anthropic"}))
        cfg = reload_config(cfg_path)
        assert cfg.model == "claude-opus-4-8"
        assert cfg.provider == "anthropic"

    def test_save_config_roundtrip(self, tmp_path):
        cfg_path = tmp_path / "config.yaml"
        cfg = MibConfig(model="my-model", provider="ollama", ollama_model="llama3.2")
        save_config(cfg, cfg_path)
        reloaded = reload_config(cfg_path)
        assert reloaded.model == "my-model"
        assert reloaded.provider == "ollama"
        assert reloaded.ollama_model == "llama3.2"

    def test_get_model_returns_configured(self, tmp_path):
        cfg_path = tmp_path / "config.yaml"
        save_config(MibConfig(model="custom-model"), cfg_path)
        reload_config(cfg_path)
        with patch("mib.config._cached", MibConfig(model="custom-model")):
            assert get_model() == "custom-model"

    def test_env_var_fallback_anthropic(self, tmp_path):
        cfg_path = tmp_path / "config.yaml"
        clean_env = {k: v for k, v in os.environ.items()
                     if k not in ("AWS_BEARER_TOKEN_BEDROCK", "ANTHROPIC_BEDROCK_BASE_URL")}
        clean_env["ANTHROPIC_API_KEY"] = "sk-test"
        with patch.dict(os.environ, clean_env, clear=True):
            cfg = reload_config(cfg_path)
        assert cfg.provider == "anthropic"

    def test_env_var_fallback_bedrock(self, tmp_path):
        cfg_path = tmp_path / "config.yaml"
        env = {
            "AWS_BEARER_TOKEN_BEDROCK": "token123",
            "ANTHROPIC_BEDROCK_BASE_URL": "https://gateway.example.com",
        }
        with patch.dict(os.environ, env):
            cfg = reload_config(cfg_path)
        assert cfg.provider == "bedrock"


# ── F3-I3: regex pre-filter in _strip_noise ───────────────────────────────────

class TestRegexPreFilter:

    def test_strip_noise_redacts_api_key(self):
        text = "my key is AKIAIOSFODNN7EXAMPLE for aws"
        result = _strip_noise(text)
        assert "AKIAIOSFODNN7EXAMPLE" not in result
        assert "[REDACTED:aws_key]" in result

    def test_strip_noise_redacts_email(self):
        text = "contact me at john.doe@example.com for details"
        result = _strip_noise(text)
        assert "john.doe@example.com" not in result

    def test_strip_noise_redacts_anthropic_key(self):
        # Real Anthropic keys are 95+ chars; the regex requires 40+ chars
        # after the sk-ant- prefix to avoid flagging short identifiers.
        key_body = "abcd" * 12  # 48 chars
        text = f"export ANTHROPIC_API_KEY=sk-ant-api03-{key_body}"
        result = _strip_noise(text)
        assert "sk-ant-api03" not in result

    def test_strip_noise_preserves_normal_text(self):
        text = "user prefers Java 21 over older versions"
        result = _strip_noise(text)
        assert "Java 21" in result

    def test_strip_noise_disabled_by_env(self):
        text = "key AKIAIOSFODNN7EXAMPLE here"
        with patch.dict(os.environ, {"MIB_DISABLE_REGEX_PRIVACY": "1"}):
            result = _strip_noise(text)
        # When disabled, AWS key should not be redacted by regex
        assert "AKIAIOSFODNN7EXAMPLE" in result

    def test_extract_events_applies_regex_before_llm(self):
        """The LLM should never see raw sensitive data in the turn text."""
        seen_prompts = []

        def capture_create(**kwargs):
            msgs = kwargs.get("messages", [])
            if msgs:
                seen_prompts.append(msgs[0].get("content", ""))
            mc = MagicMock(); mc.text = "[]"
            mr = MagicMock(); mr.content = [mc]
            return mr

        llm = MagicMock()
        llm.messages.create.side_effect = capture_create

        transcript = "Human: my aws key is AKIAIOSFODNN7EXAMPLE\nAssistant: ok"
        extract_events(transcript, llm=llm)

        for prompt in seen_prompts:
            assert "AKIAIOSFODNN7EXAMPLE" not in prompt, \
                "Regex pre-filter must redact key before it reaches the LLM"


# ── F3-I4: graceful fallback ──────────────────────────────────────────────────

class TestGracefulFallback:

    def test_privacy_filter_llm_down_with_regex_enabled(self):
        """When LLM fails and regex is enabled, events get cleared via regex path."""
        failing_llm = MagicMock()
        failing_llm.messages.create.side_effect = ConnectionError("timeout")

        events = [
            Event(
                event_id="ev-1", session_id="s-1", session_date=date.today(),
                turn=1, speaker="user", raw_excerpt="clean content",
                signal_type=SignalType.KNOWLEDGE_SIGNAL,
                candidate_type=MemoryType.KNOWLEDGE,
                candidate_content="project uses Java 21",
                candidate_confidence=0.80,
                privacy_cleared=False,
            )
        ]
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("MIB_DISABLE_REGEX_PRIVACY", None)
            result = _privacy_filter(failing_llm, events)

        assert len(result) == 1
        assert result[0].privacy_cleared is True

    def test_privacy_filter_llm_down_regex_disabled_drops_all(self):
        """When LLM fails AND regex is disabled, drop all events (conservative)."""
        failing_llm = MagicMock()
        failing_llm.messages.create.side_effect = ConnectionError("timeout")

        events = [
            Event(
                event_id="ev-1", session_id="s-1", session_date=date.today(),
                turn=1, speaker="user", raw_excerpt="content",
                signal_type=SignalType.KNOWLEDGE_SIGNAL,
                candidate_type=MemoryType.KNOWLEDGE,
                candidate_content="some content",
                candidate_confidence=0.80,
                privacy_cleared=False,
            )
        ]
        with patch.dict(os.environ, {"MIB_DISABLE_REGEX_PRIVACY": "1"}):
            result = _privacy_filter(failing_llm, events)

        assert len(result) == 0

    def test_retry_decorator_retries_on_rate_limit(self):
        call_count = [0]

        @llm_retry(max_attempts=3, base_delay=0.0)
        def flaky():
            call_count[0] += 1
            exc = Exception("rate limit 429")
            raise exc

        with pytest.raises(Exception):
            flaky()

        assert call_count[0] == 3, "Should retry 3 times on rate-limit error"

    def test_retry_decorator_does_not_retry_non_transient(self):
        call_count = [0]

        @llm_retry(max_attempts=3, base_delay=0.0)
        def fast_fail():
            call_count[0] += 1
            raise ValueError("bad request — not retryable")

        with pytest.raises(ValueError):
            fast_fail()

        assert call_count[0] == 1, "Should NOT retry on non-transient errors"

    def test_is_retryable_recognises_rate_limit(self):
        assert _is_retryable(Exception("rate limit exceeded")) is True

    def test_is_retryable_rejects_value_error(self):
        assert _is_retryable(ValueError("bad input")) is False


# ── F3-I5: OllamaClient ───────────────────────────────────────────────────────

class TestOllamaClient:

    def test_ollama_client_interface(self):
        """OllamaClient must expose .messages.create returning .content[0].text"""
        client = OllamaClient(base_url="http://localhost:11434", model="llama3.1:8b")
        assert hasattr(client, "messages")
        assert hasattr(client.messages, "create")

    def test_ollama_client_is_available_false_when_unreachable(self):
        client = OllamaClient(base_url="http://127.0.0.1:19999")
        assert client.is_available() is False

    def test_ollama_response_structure(self):
        """_Response mimics the Anthropic response interface."""
        r = _Response("hello world")
        assert r.content[0].text == "hello world"

    def test_ollama_messages_create_calls_endpoint(self):
        """Verify the POST payload and URL construction."""
        captured = {}

        def mock_post(url, payload):
            captured["url"] = url
            captured["payload"] = payload
            return json.dumps({"message": {"content": "test response"}})

        client = OllamaClient(base_url="http://localhost:11434", model="llama3.1:8b")
        with patch("mib.providers.ollama._post_json", side_effect=mock_post):
            result = client.messages.create(
                model="llama3.1:8b",
                max_tokens=100,
                messages=[{"role": "user", "content": "hello"}],
            )

        assert captured["url"] == "http://localhost:11434/api/chat"
        assert captured["payload"]["model"] == "llama3.1:8b"
        assert result.content[0].text == "test response"

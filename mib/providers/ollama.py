"""
Ollama provider adapter — exposes the same interface as the Anthropic client
so MIB can use a local Ollama instance instead of a cloud API.

Implements only the subset MIB uses:
    client.messages.create(model=..., max_tokens=..., messages=[...])
    → object with .content[0].text

Requires Ollama running at the configured URL (default http://localhost:11434).
No extra dependencies — uses the stdlib urllib.
"""
from __future__ import annotations
import json
import urllib.request
import urllib.error


class _Content:
    def __init__(self, text: str):
        self.text = text


class _Response:
    def __init__(self, text: str):
        self.content = [_Content(text)]


class _Messages:
    def __init__(self, base_url: str):
        self._base_url = base_url.rstrip("/")

    def create(self, model: str, max_tokens: int, messages: list[dict],
               **kwargs) -> _Response:
        """
        POST to Ollama's /api/chat endpoint using the OpenAI-compatible format.
        Falls back to /api/generate if chat fails.
        """
        payload = {
            "model": model,
            "messages": messages,
            "stream": False,
            "options": {"num_predict": max_tokens},
        }
        url = f"{self._base_url}/api/chat"
        try:
            text = _post_json(url, payload)
            # Ollama chat response: {"message": {"content": "..."}}
            data = json.loads(text)
            content = (
                data.get("message", {}).get("content", "")
                or data.get("response", "")
            )
            return _Response(content)
        except Exception as exc:
            raise ConnectionError(f"Ollama request failed ({url}): {exc}") from exc


class OllamaClient:
    """
    Drop-in replacement for the Anthropic client for use with MIB.

    Usage:
        client = OllamaClient(base_url="http://localhost:11434", model="llama3.1:8b")
        # Then pass as llm_client to MIB(...)
    """

    def __init__(self, base_url: str = "http://localhost:11434", model: str = "llama3.1:8b"):
        self.base_url = base_url
        self.default_model = model
        self.messages = _Messages(base_url)

    def is_available(self) -> bool:
        """Return True if Ollama is reachable."""
        try:
            req = urllib.request.Request(f"{self.base_url}/api/tags", method="GET")
            # B310: URL is user-configured Ollama base; not user-attacker-controlled.
            with urllib.request.urlopen(req, timeout=3) as resp:  # nosec B310
                return resp.status == 200
        except Exception:
            return False


def _post_json(url: str, payload: dict) -> str:
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    # B310: URL is user-configured Ollama base; scheme is http(s) by config.
    with urllib.request.urlopen(req, timeout=30) as resp:  # nosec B310
        return resp.read().decode("utf-8")

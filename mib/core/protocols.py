"""
Public protocols for MIB.

Third-party providers can plug in any object that satisfies ``LLMClient``.
The shape mirrors the subset of the Anthropic Python client that MIB actually
uses, which is also what ``mib.providers.ollama.OllamaClient`` re-implements.

Why a Protocol and not an ABC: providers are most often pre-existing SDK
objects (``anthropic.Anthropic``, a custom HTTP wrapper, an in-memory fake
for tests). Forcing them to subclass an ABC would be invasive — structural
typing keeps the door open without imports.
"""
from __future__ import annotations

from typing import Protocol, Sequence, runtime_checkable


@runtime_checkable
class LLMTextBlock(Protocol):
    """One element of a response's ``content`` array.

    The only field MIB reads is ``text``. Provider responses that wrap text in
    other shapes must adapt to this surface (see ``OllamaClient._Content``).
    """

    text: str


@runtime_checkable
class LLMResponse(Protocol):
    """Return value of ``LLMClient.messages.create(...)``.

    MIB always reads ``response.content[0].text``.
    """

    content: Sequence[LLMTextBlock]


@runtime_checkable
class LLMMessages(Protocol):
    """The ``messages`` accessor on the client object."""

    def create(
        self,
        *,
        model: str,
        max_tokens: int,
        messages: list[dict],
        **kwargs,
    ) -> LLMResponse:
        """Send a chat-style request and return a response with ``content``.

        ``messages`` is a list of ``{"role": "user" | "assistant", "content": str}``
        objects following the Anthropic SDK shape.
        """
        ...


@runtime_checkable
class LLMClient(Protocol):
    """The minimal interface MIB uses to talk to a language model.

    Any object with a ``.messages.create(...)`` method that returns a response
    whose ``.content[0].text`` is a string is a valid client.

    Reference implementations:
      - ``anthropic.Anthropic`` (cloud / Bedrock)
      - ``mib.providers.ollama.OllamaClient`` (local, HTTP-only)
      - Test doubles in ``tests/conftest.py``
    """

    messages: LLMMessages

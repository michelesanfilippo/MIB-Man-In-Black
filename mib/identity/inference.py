"""
Identity inference — builds a multi-axis identity representation
from observed behaviour, not user declarations.

Axes: technical, domain, style, collaboration, temporal
Each axis has independent confidence and decay rate.
"""
from __future__ import annotations
from typing import TYPE_CHECKING

from mib.core.models import MemoryType

if TYPE_CHECKING:
    from mib.memory.store import MemoryStore

IDENTITY_AXES = ["technical", "domain", "style", "collaboration", "temporal"]

# Axis-specific decay (faster axes change more often)
AXIS_DECAY: dict[str, float] = {
    "technical":     0.05,
    "domain":        0.01,
    "style":         0.02,
    "collaboration": 0.005,
    "temporal":      0.08,
}

# Minimum entries needed before asserting an identity claim on an axis
MIN_SIGNALS_FOR_AXIS = 3


class IdentityInference:
    """
    Infers identity axes from patterns, knowledge, and preferences
    using the LLM as a classifier.
    """

    def __init__(self, store: "MemoryStore", llm=None):
        self.store = store
        self.llm = llm

    def infer(self) -> dict:
        """
        Run inference on active entries and update identity.yaml.
        Returns dict of axis → {content, confidence}.
        """
        if not self.llm:
            return {}

        # Gather signals: patterns, knowledge, preferences
        signals = [
            e for e in self.store.all_active()
            if e.type in {MemoryType.PATTERN, MemoryType.KNOWLEDGE, MemoryType.PREFERENCE, MemoryType.FACT}
        ]

        if len(signals) < MIN_SIGNALS_FOR_AXIS:
            return {}

        signals_text = "\n".join(
            f"- [{e.type.value}] {e.content} (confidence: {e.confidence:.2f})"
            for e in signals[:50]  # cap to avoid huge prompts
        )

        prompt = _INFERENCE_PROMPT.format(signals=signals_text)

        try:
            response = self.llm.messages.create(
                model="claude-haiku-4-5-20251001",  # cheapest model — classification task
                max_tokens=800,
                messages=[{"role": "user", "content": prompt}],
            )
            raw = response.content[0].text
            axes = _parse_axes_response(raw)
        except Exception:
            return {}

        # Apply confidence from signal volume and diversity
        for axis_name, axis_data in axes.items():
            axis_data["confidence"] = self._compute_axis_confidence(
                axis_name, signals, axis_data["confidence"]
            )
            axis_data["decay_rate"] = AXIS_DECAY.get(axis_name, 0.02)

        self.store.update_identity_axes(axes)
        return axes

    def _compute_axis_confidence(
        self, axis: str, signals: list, llm_confidence: float
    ) -> float:
        """
        Adjust LLM-reported confidence by signal volume and diversity.
        """
        # Volume bonus: more corroborating signals → higher confidence
        volume = min(len(signals) / 20.0, 1.0)
        # Blend LLM confidence with volume signal
        return round(llm_confidence * 0.7 + volume * 0.3, 3)


_INFERENCE_PROMPT = """
You are MIB's identity inference engine. Given the following memory signals observed
from a user's behaviour with an AI agent, infer what can be said about their identity
across each axis.

SIGNALS:
{signals}

For each axis below, provide:
1. A short content string (max 10 words) describing what you can infer
2. A confidence value 0.0–1.0 based on how much evidence supports it
3. Leave the axis empty ({{}}) if there is not enough evidence

Axes: technical, domain, style, collaboration, temporal

Respond ONLY with valid JSON in this format:
{{
  "technical":     {{"content": "...", "confidence": 0.0}},
  "domain":        {{"content": "...", "confidence": 0.0}},
  "style":         {{"content": "...", "confidence": 0.0}},
  "collaboration": {{"content": "...", "confidence": 0.0}},
  "temporal":      {{"content": "...", "confidence": 0.0}}
}}

Rules:
- Only assert what the signals clearly support
- Do NOT invent claims not evidenced in the signals
- If confidence < 0.4, set content to "" and confidence to 0.0
- Be specific: "frontend developer, React/TS" not just "developer"
"""


def _parse_axes_response(raw: str) -> dict:
    import json
    import re
    try:
        match = re.search(r"\{.*\}", raw, re.DOTALL)
        if match:
            data = json.loads(match.group())
            return {
                k: v for k, v in data.items()
                if isinstance(v, dict) and v.get("content") and v.get("confidence", 0) > 0
            }
    except Exception:
        pass
    return {}

"""
Event extraction — transforms a raw session transcript into structured Event objects.

Two-pass pipeline:
  Pass 1 (raw extraction): LLM identifies candidate signals from each turn
  Pass 2 (consolidation):  Deduplicates signals that express the same concept
  Pass 3 (privacy filter): LLM-driven, strips PII and credentials

The extractor is conservative by default — it is better to miss a signal
than to inject noise into the DNA.
"""
from __future__ import annotations
import json
import re
import uuid
from datetime import date
from typing import Optional

from mib.core.models import Event, MemoryType, SignalType
from mib.config import get_model as _get_model
from mib.utils.llm_retry import llm_retry_call

# A turn that is shorter than this is too thin to extract from
MIN_TURN_CHARS = 40

# Extraction won't look at > N chars per turn to keep prompts lean
MAX_TURN_CHARS = 2000

# Max candidates extracted per turn (guards against noisy over-extraction)
MAX_CANDIDATES_PER_TURN = 3

# Turns that look like pure code blocks or tool output — skip extraction
_CODE_BLOCK_RE = re.compile(r"^```", re.MULTILINE)
_TOOL_OUTPUT_MARKERS = ("<tool_result", "<function_result", "Exit code:", "$ ", ">>> ")

# Signals that only make sense if spoken by the user
_USER_ONLY_SIGNALS = {
    SignalType.CORRECTION,
    SignalType.PREFERENCE_SIGNAL,
    SignalType.GOAL_SIGNAL,
    SignalType.CONSTRAINT_SIGNAL,
}


def extract_events(
    transcript: str,
    session_id: Optional[str] = None,
    session_date: Optional[date] = None,
    llm=None,
) -> list[Event]:
    """
    Entry point. Returns a deduplicated, privacy-cleared list of Event objects.

    Falls back to an empty list if no LLM is available (the store still runs
    but no new DNA is learned this session).
    """
    if not llm or not transcript.strip():
        return []

    sid = session_id or f"s-{uuid.uuid4().hex[:8]}"
    today = session_date or date.today()

    turns = _split_turns(transcript)
    raw_candidates: list[dict] = []

    for turn_idx, (speaker, text) in enumerate(turns):
        if not _is_extractable(text):
            continue
        extracted = _extract_from_turn(llm, speaker, text, turn_idx, sid, today)
        raw_candidates.extend(extracted)

    if not raw_candidates:
        return []

    consolidated = _consolidate(llm, raw_candidates)
    events = _build_events(consolidated, sid, today)
    events = _detect_migrations(llm, events)
    events = _privacy_filter(llm, events)
    return events


# ── Turn parsing ──────────────────────────────────────────────────────────────

def _split_turns(transcript: str) -> list[tuple[str, str]]:
    """
    Parse a transcript into (speaker, text) pairs.

    Supports formats:
      - "Human: ..." / "Assistant: ..."        (Claude API style)
      - "User: ..."  / "Assistant: ..."        (common variant)
      - Bare blocks separated by blank lines   (fallback — treated as assistant)

    Strips code blocks and tool output from the text body before returning.
    """
    # Try structured speaker markers first
    pattern = re.compile(
        r"^(Human|User|Assistant|HUMAN|USER|ASSISTANT)\s*:\s*",
        re.MULTILINE,
    )
    parts = pattern.split(transcript.strip())

    if len(parts) >= 3:
        # parts = ["", "Human", "text", "Assistant", "text", ...]
        turns = []
        for i in range(1, len(parts) - 1, 2):
            speaker_raw = parts[i].strip().lower()
            speaker = "user" if speaker_raw in ("human", "user") else "assistant"
            text = parts[i + 1].strip()
            text = _strip_noise(text)
            if text:
                turns.append((speaker, text))
        return turns

    # Fallback: split on blank lines, attribute to assistant
    blocks = re.split(r"\n{2,}", transcript.strip())
    return [("assistant", _strip_noise(b.strip())) for b in blocks if b.strip()]


_REGEX_PRIVACY_DISABLED = False  # override with env MIB_DISABLE_REGEX_PRIVACY=1


def _strip_noise(text: str) -> str:
    """Remove code blocks and tool output from turn text."""
    import os
    global _REGEX_PRIVACY_DISABLED
    _REGEX_PRIVACY_DISABLED = os.environ.get("MIB_DISABLE_REGEX_PRIVACY") == "1"

    # Remove fenced code blocks
    text = re.sub(r"```[\s\S]*?```", "[CODE]", text)
    # Remove inline code spanning > 50 chars (likely command output)
    text = re.sub(r"`[^`]{50,}`", "[CODE]", text)
    # Regex privacy pre-filter: redact known sensitive patterns before LLM sees them
    if not _REGEX_PRIVACY_DISABLED:
        from mib.utils.redact import redact
        text = redact(text)
    return text.strip()


def _is_extractable(text: str) -> bool:
    """Return False for turns that are too short or pure tool output."""
    if len(text) < MIN_TURN_CHARS:
        return False
    for marker in _TOOL_OUTPUT_MARKERS:
        if text.startswith(marker):
            return False
    # If > 70% of the turn is [CODE] placeholders after stripping, skip
    code_fraction = text.count("[CODE]") * 6 / max(len(text), 1)
    return code_fraction < 0.70


# ── LLM pass 1 — extraction per turn ─────────────────────────────────────────

_MIGRATION_PROMPT = """\
You are MIB's migration detector. Examine the following memory candidates extracted \
from a session and identify which ones express a TRANSITION (migrated from X to Y, \
no longer uses X, switched from X to Y).

CANDIDATES:
{candidates}

For each candidate that expresses a transition output an object:
{{
  "candidate_content": "<same content as input>",
  "polarity": "positive",
  "supersedes_hints": ["<old value 1>", "<old value 2>"]
}}

Rules:
- supersedes_hints must be SHORT strings (2-5 words) that uniquely identify the old fact
  (e.g. "Java 8", "Spring Boot 2", "uses React")
- Only output entries for candidates that are clearly replacements; skip the rest
- If no candidates express transitions, output []

Output ONLY a JSON array.
"""

_EXTRACT_PROMPT = """\
You are MIB's signal extractor. Your job: identify memory-worthy signals from a \
single conversation turn.

SPEAKER: {speaker}
TURN TEXT:
{text}

Memory signals to detect:
- knowledge_signal   → factual domain knowledge (tech, tools, architecture decisions)
- preference_signal  → stated or implied preferences ("I prefer", "I like", "we always")
- correction         → user corrects the assistant about facts or their own preferences
- confirmation       → user explicitly confirms an assumption or fact as correct
- contradiction      → statement contradicts established facts
- goal_signal        → goal, task, or intent that spans more than one session
- constraint_signal  → a rule, restriction, or non-negotiable ("never", "always", "must")

Output ONLY a JSON array. Each element:
{{
  "signal_type": "<one of the 7 types above>",
  "candidate_type": "<identity|value|constraint|pattern|fact|knowledge|preference|goal>",
  "candidate_content": "<concise, self-contained statement, max 15 words>",
  "confidence": <0.0–1.0>,
  "raw_excerpt": "<verbatim phrase from the turn that caused this — max 80 chars>"
}}

Rules:
- Return [] if there are no clear memory-worthy signals
- Exclude signals about THIS session only ("for this task", "right now")
- Exclude signals that reflect the assistant's knowledge, not the user's
- For assistant turns: only extract knowledge_signal and confirmation
- Limit to {max_candidates} signals per turn
- confidence < 0.50 → do not include
- candidate_content must be stated as a fact ("user prefers X", "project uses Y")
"""


def _extract_from_turn(
    llm,
    speaker: str,
    text: str,
    turn_idx: int,
    session_id: str,
    session_date: date,
) -> list[dict]:
    """Call LLM to extract raw signal candidates from a single turn."""
    truncated = text[:MAX_TURN_CHARS]
    prompt = _EXTRACT_PROMPT.format(
        speaker=speaker,
        text=truncated,
        max_candidates=MAX_CANDIDATES_PER_TURN,
    )

    try:
        response = llm_retry_call(
            llm.messages.create,
            model=_get_model(),
            max_tokens=600,
            messages=[{"role": "user", "content": prompt}],
        )
        raw = response.content[0].text.strip()
    except Exception as exc:
        from mib.utils.logging import log_error
        log_error("extractor:extract_turn", "mib", exc)
        return []

    candidates = _parse_json_array(raw)
    if not candidates:
        return []

    result = []
    for c in candidates:
        try:
            sig = SignalType(c["signal_type"])
            ctype = MemoryType(c["candidate_type"])
            conf = float(c.get("confidence", 0.6))
        except (KeyError, ValueError):
            continue

        # Enforce user-only signal restriction
        if speaker == "assistant" and sig in _USER_ONLY_SIGNALS:
            continue

        if conf < 0.50:
            continue

        result.append({
            "turn": turn_idx,
            "speaker": speaker,
            "signal_type": sig.value,
            "candidate_type": ctype.value,
            "candidate_content": str(c.get("candidate_content", ""))[:200],
            "candidate_confidence": conf,
            "raw_excerpt": str(c.get("raw_excerpt", ""))[:200],
            "session_id": session_id,
            "session_date": session_date.isoformat(),
        })

    return result


# ── LLM pass 2 — consolidation ────────────────────────────────────────────────

_CONSOLIDATE_PROMPT = """\
You are MIB's consolidation engine. Given a list of candidate memory signals extracted \
from a single session, remove duplicates and merge signals that express the same concept.

CANDIDATES:
{candidates}

Rules:
- Merge signals with the same meaning into a single entry (highest confidence wins)
- Keep the most specific, self-contained candidate_content formulation
- Discard signals that are sub-facts of a stronger signal already present
- Never invent content not present in the original candidates
- Preserve all unique signals even if only one instance

Output ONLY a JSON array using the same schema as the input.
"""


def _consolidate(llm, candidates: list[dict]) -> list[dict]:
    """Deduplicate and merge candidate signals within a session."""
    if len(candidates) <= 1:
        return candidates

    candidates_text = json.dumps(candidates, ensure_ascii=False, indent=2)
    prompt = _CONSOLIDATE_PROMPT.format(candidates=candidates_text[:4000])

    try:
        response = llm_retry_call(
            llm.messages.create,
            model=_get_model(),
            max_tokens=1200,
            messages=[{"role": "user", "content": prompt}],
        )
        raw = response.content[0].text.strip()
        merged = _parse_json_array(raw)
        if merged:
            return merged
    except Exception as exc:
        from mib.utils.logging import log_error
        log_error("extractor:consolidate", "mib", exc)

    # Fallback: return original candidates (no consolidation)
    return candidates


# ── Build Event objects ───────────────────────────────────────────────────────

def _build_events(candidates: list[dict], session_id: str, session_date: date) -> list[Event]:
    events = []
    for c in candidates:
        try:
            event = Event(
                event_id=f"ev-{uuid.uuid4().hex[:8]}",
                session_id=session_id,
                session_date=date.fromisoformat(c.get("session_date", session_date.isoformat())),
                turn=int(c.get("turn", 0)),
                speaker=str(c.get("speaker", "user")),
                raw_excerpt=str(c.get("raw_excerpt", ""))[:300],
                signal_type=SignalType(c["signal_type"]),
                candidate_type=MemoryType(c["candidate_type"]),
                candidate_content=str(c["candidate_content"])[:300],
                candidate_confidence=float(c.get("candidate_confidence", 0.60)),
                privacy_cleared=False,
            )
            events.append(event)
        except (KeyError, ValueError):
            continue
    return events


# ── LLM pass 3 — migration detection ────────────────────────────────────────

# Regex patterns that hint at a migration/transition without LLM involvement.
_MIGRATION_RE = re.compile(
    r"\b(migrat|switch(ed)?|moved?\s+from|no\s+longer\s+use[sd]?|"
    r"replac(ed?|ing)|upgrad(ed?|ing)|from\s+\w+\s+to\s+\w+)\b",
    re.IGNORECASE,
)


def _detect_migrations(llm, events: list[Event]) -> list[Event]:
    """
    Enrich events that express a migration/supersession with polarity and
    supersedes_hints, using a lightweight regex pre-check before the LLM call.
    """
    if not events or not llm:
        return events

    # Pre-filter: only send events whose content looks like a transition
    migration_candidates = [
        e for e in events
        if _MIGRATION_RE.search(e.candidate_content) or _MIGRATION_RE.search(e.raw_excerpt)
    ]
    if not migration_candidates:
        return events

    candidates_payload = [
        {"candidate_content": e.candidate_content, "event_id": e.event_id}
        for e in migration_candidates
    ]
    prompt = _MIGRATION_PROMPT.format(
        candidates=json.dumps(candidates_payload, ensure_ascii=False, indent=2)[:3000]
    )

    try:
        response = llm_retry_call(
            llm.messages.create,
            model=_get_model(),
            max_tokens=600,
            messages=[{"role": "user", "content": prompt}],
        )
        raw = response.content[0].text.strip()
        verdicts = _parse_json_array(raw)
    except Exception as exc:
        from mib.utils.logging import log_error
        log_error("extractor:detect_migrations", "mib", exc)
        return events

    # Build lookup by content (LLM echoes back candidate_content, not event_id)
    verdict_map: dict[str, dict] = {
        v["candidate_content"]: v for v in verdicts if "candidate_content" in v
    }

    enriched = []
    for e in events:
        verdict = verdict_map.get(e.candidate_content)
        if verdict:
            hints = verdict.get("supersedes_hints", [])
            if isinstance(hints, list):
                e = e.model_copy(update={
                    "polarity": "positive",
                    "supersedes_hints": [str(h) for h in hints if h],
                })
        enriched.append(e)
    return enriched


# ── LLM pass 4 — privacy filter ──────────────────────────────────────────────

_PRIVACY_PROMPT = """\
You are MIB's privacy filter. Examine each memory candidate and determine if it \
contains sensitive information that should NOT be stored.

CANDIDATES:
{candidates}

Mark a candidate as unsafe (safe: false) if it contains:
- Credentials, passwords, API keys, tokens, secrets
- Personal identifiers: full names (not role names), email addresses, phone numbers
- Internal IP addresses, hostnames, or internal URLs
- Financial data, health data, or legally sensitive information
- Any verbatim secret even if partial

Output ONLY a JSON array, same objects with an added "safe" boolean field.
If a candidate is unsafe, also add "redacted_content" with the sensitive parts \
replaced by [REDACTED].
"""


def _privacy_filter(llm, events: list[Event]) -> list[Event]:
    """Run privacy check and discard or redact unsafe events."""
    if not events:
        return []

    candidates = [
        {
            "event_id": e.event_id,
            "candidate_content": e.candidate_content,
            "raw_excerpt": e.raw_excerpt,
        }
        for e in events
    ]
    candidates_text = json.dumps(candidates, ensure_ascii=False, indent=2)
    prompt = _PRIVACY_PROMPT.format(candidates=candidates_text[:3000])

    try:
        response = llm_retry_call(
            llm.messages.create,
            model=_get_model(),
            max_tokens=1200,
            messages=[{"role": "user", "content": prompt}],
        )
        raw = response.content[0].text.strip()
        verdicts = _parse_json_array(raw)
    except Exception as exc:
        from mib.utils.logging import log_error
        log_error("extractor:privacy_filter", "mib", exc)
        # Graceful fallback: if regex pre-filter already ran, mark events as cleared.
        # Otherwise drop all (conservative) — never inject potentially-sensitive data.
        import os
        if os.environ.get("MIB_DISABLE_REGEX_PRIVACY") != "1":
            # Regex already ran in _strip_noise — content is safe enough to keep
            return [e.model_copy(update={"privacy_cleared": True}) for e in events]
        return []  # regex disabled and LLM down → drop all, log already written

    verdict_map: dict[str, dict] = {v["event_id"]: v for v in verdicts if "event_id" in v}
    cleared = []
    for e in events:
        verdict = verdict_map.get(e.event_id, {})
        if not verdict.get("safe", True):
            redacted = verdict.get("redacted_content")
            if redacted:
                e = e.model_copy(update={
                    "candidate_content": redacted,
                    "privacy_cleared": True,
                })
                cleared.append(e)
            # else: drop entirely
        else:
            e = e.model_copy(update={"privacy_cleared": True})
            cleared.append(e)

    return cleared


# ── Helpers ───────────────────────────────────────────────────────────────────

def _parse_json_array(raw: str) -> list[dict]:
    """Extract and parse a JSON array from a potentially noisy LLM response."""
    try:
        # Strip markdown fences if present
        clean = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw.strip(), flags=re.MULTILINE)
        # Find the outermost array
        match = re.search(r"\[[\s\S]*\]", clean)
        if match:
            data = json.loads(match.group())
            if isinstance(data, list):
                return [item for item in data if isinstance(item, dict)]
    except (json.JSONDecodeError, ValueError):
        pass
    return []

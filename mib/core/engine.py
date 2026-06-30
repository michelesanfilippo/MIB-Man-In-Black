"""
MIB core engine — orchestrates all subsystems.
"""
from __future__ import annotations
from pathlib import Path
from typing import Optional

from mib.core.models import Event, HealthReport
from mib.core.protocols import LLMClient
from mib.config import get_model as _get_model
from mib.memory.store import MemoryStore
from mib.trigger.scorer import TriggerScorer
from mib.neuralyzer.neuralyzer import Neuralyzer
from mib.identity.inference import IdentityInference
from mib.health.scorer import HealthScorer
from mib.learn.mib_learn import MibLearn
from mib.extraction.extractor import extract_events
from mib.utils.lock import file_lock


class MIB:
    """
    Main MIB interface. Orchestrates store, trigger, neuralyzer, identity,
    health, and learn subsystems.

    Usage:
        m = MIB(agent="leo")
        context = m.inject_context()
        m.process_session(events)
    """

    def __init__(
        self,
        agent: str = "user",
        base_dir: Optional[Path] = None,
        llm_client: Optional[LLMClient] = None,
    ):
        self.agent = agent
        self.base_dir = base_dir or Path.home() / ".mib"
        self.llm = llm_client

        agent_dir = self.base_dir / "agents" / agent
        agent_dir.mkdir(parents=True, exist_ok=True)
        (agent_dir / "archive").mkdir(exist_ok=True)
        (agent_dir / "telemetry").mkdir(exist_ok=True)
        (self.base_dir / "shared").mkdir(parents=True, exist_ok=True)

        self.store = MemoryStore(agent_dir)
        self.trigger = TriggerScorer(self.store)
        self.neuralyzer = Neuralyzer(self.store, self.llm)
        self.identity = IdentityInference(self.store, self.llm)
        self.health = HealthScorer(self.store)
        self.learn = MibLearn(self.store, self.trigger)

        # In-memory reinforcement buffer — flushed at session_end
        self._reinforcement_buffer: dict[str, float] = {}

    # ── Session hooks ─────────────────────────────────────────────────────────

    def session_start(self, topic: Optional[str] = None) -> str:
        """
        Hook: SessionStart.
        Returns the DNA context string to inject into the agent's system prompt.
        Also runs ACR housekeeping and semantic recall (falls back to keyword recall).
        """
        self.store.cleanup_expired_archive()
        context_parts = [self.store.build_context_injection()]

        if not self.store.all_active():
            context_parts.append(
                "\n[MIB — first session]\n"
                "  MIB is active and learning. Your preferences and context will\n"
                "  accumulate across sessions. No action required."
            )

        if topic:
            recalled = (
                self._semantic_recall(topic)
                if self.llm
                else self.store.active_recall(topic)
            )
            if recalled:
                context_parts.append("\n[MIB recovered from archive]\n" + "\n".join(
                    f"- [{e.type}] {e.content}" for e in recalled
                ))

        return "\n".join(context_parts)

    def stop(self, referenced_ids: list[str]) -> None:
        """
        Hook: Stop (after each response).
        Lightweight — only buffers reinforcements, zero disk I/O.
        """
        for entry_id in referenced_ids:
            self._reinforcement_buffer[entry_id] = (
                self._reinforcement_buffer.get(entry_id, 0.0) + 0.03
            )

    def session_end(self, events: list[Event], session_transcript: str = "") -> HealthReport:
        """
        Hook: SessionEnd.
        Full pipeline: flush buffer, extract events, update confidences,
        conflict sweep, evaluate promotions, trigger check, neuralyze, learn.

        If events is empty but session_transcript is provided, extraction runs
        automatically using the LLM client supplied at init time.

        Protected by a cross-process file lock to prevent concurrent runs from
        corrupting the DNA YAML files.
        """
        lock_path = self.base_dir / "agents" / self.agent / ".lock"
        try:
            with file_lock(lock_path, timeout=10.0):
                self.store.begin_session()
                try:
                    return self._session_end_inner(events, session_transcript)
                finally:
                    self.store.end_session()
        except TimeoutError:
            raise TimeoutError(
                "MIB could not acquire the session lock — another MIB process may "
                "still be running. Wait a few seconds and retry, or delete the lock "
                f"file manually: {lock_path}"
            )

    def _session_end_inner(self, events: list[Event], session_transcript: str = "") -> HealthReport:
        # 0. Archive housekeeping (also runs at session_start)
        self.store.cleanup_expired_archive()

        # 1. Flush manual reinforcement buffer (from hook stop if used)
        self.store.apply_reinforcements(self._reinforcement_buffer)
        self._reinforcement_buffer.clear()

        # 2. Auto-extract if caller passed a transcript but no pre-extracted events
        if not events and session_transcript:
            events = extract_events(
                transcript=session_transcript,
                llm=self.llm,
            )

        # 2b. Auto-reinforce entries referenced in the transcript (LLM matching)
        if session_transcript and self.llm:
            self._auto_reinforce(session_transcript)

        # 3. Privacy filter + write new entries from events
        self.store.ingest_events(events, self.llm)

        # 4. Decay all entries
        self.store.apply_decay()

        # 5. Conflict sweep
        self.store.conflict_sweep()

        # 6. Evaluate promotions
        self.store.evaluate_promotions()

        # 7. Trigger score
        score = self.trigger.compute()

        # 8. Neuralyzation if triggered
        if score.should_fire:
            self.neuralyzer.run(dry_run=False)

        # 9. Identity inference
        self.identity.infer()

        # 10. mib learn
        self.learn.run(session_transcript=session_transcript)

        # 11. Record active entry count for growth velocity tracking
        self.store.append_session_count()

        # 12. Weekly snapshot (background thread, non-blocking)
        try:
            from mib.utils.snapshot import maybe_snapshot_async
            maybe_snapshot_async(self.store.path)
        except Exception as exc:
            from mib.utils.logging import log_error
            log_error("engine:snapshot", self.agent, exc)

        # 13. Advance and expire pending petitions
        self.store.expire_old_petitions()

        # 14. Return health report
        return self.health.compute()

    # ── LLM-powered helpers ───────────────────────────────────────────────────

    _SEMANTIC_RECALL_PROMPT = """\
Given this session topic, return the IDs of archived memory entries that are \
semantically relevant. Return ONLY a JSON array of ID strings. Return [] if none \
are relevant.

SESSION TOPIC: {topic}

ARCHIVED ENTRIES:
{entries}
"""

    def _semantic_recall(self, topic: str) -> list:
        """LLM-powered semantic recall over the archive. Falls back to keyword recall."""
        archived = self.store.all_archived()
        if not archived:
            return []

        # Keyword pass first — if it finds nothing, use LLM for the full archive
        keyword_hits = self.store.active_recall(topic)
        if keyword_hits:
            return keyword_hits

        # LLM pass — capped at 40 entries to keep prompt lean
        candidates = archived[:40]
        entries_text = "\n".join(
            f'  {{"id": "{e.original_id}", "type": "{e.type}", "content": "{e.content}"}}'
            for e in candidates
        )
        prompt = self._SEMANTIC_RECALL_PROMPT.format(topic=topic, entries=entries_text)
        try:
            response = self.llm.messages.create(
                model=_get_model(),
                max_tokens=200,
                messages=[{"role": "user", "content": prompt}],
            )
            import json
            import re
            raw = response.content[0].text.strip()
            match = re.search(r"\[[\s\S]*\]", raw)
            if not match:
                return []
            ids = json.loads(match.group())
            id_set = set(ids)
            return [e for e in candidates if e.original_id in id_set][:5]
        except Exception as exc:
            from mib.utils.logging import log_error
            log_error("engine:semantic_recall", self.agent, exc)
            return []

    _AUTO_REINFORCE_PROMPT = """\
Given this session transcript and a list of active memory entries, identify which \
entries were implicitly or explicitly referenced or confirmed during the session.

Return ONLY a JSON array of entry ID strings that were clearly used or confirmed. \
Return [] if none. Be conservative — only include entries with clear evidence.

ACTIVE ENTRIES:
{entries}

SESSION TRANSCRIPT (last 3000 chars):
{transcript}
"""

    def _auto_reinforce(self, transcript: str) -> None:
        """
        After a session, ask Haiku which active entries were implicitly referenced.
        Reinforces them so their decay restarts from today.
        This replaces the manual --ids mechanism of hook stop.
        """
        active = self.store.all_active()
        if not active:
            return

        entries_text = "\n".join(
            f'  {{"id": "{e.id}", "type": "{e.type}", "content": "{e.content}"}}'
            for e in active[:60]  # cap at 60 to keep the prompt manageable
        )
        prompt = self._AUTO_REINFORCE_PROMPT.format(
            entries=entries_text,
            transcript=transcript[-3000:],
        )
        try:
            response = self.llm.messages.create(
                model=_get_model(),
                max_tokens=300,
                messages=[{"role": "user", "content": prompt}],
            )
            import json
            import re
            raw = response.content[0].text.strip()
            match = re.search(r"\[[\s\S]*\]", raw)
            if not match:
                return
            ids = json.loads(match.group())
            if ids:
                buffer = {entry_id: 0.04 for entry_id in ids if isinstance(entry_id, str)}
                self.store.apply_reinforcements(buffer)
        except Exception as exc:
            from mib.utils.logging import log_error
            log_error("engine:auto_reinforce", self.agent, exc)

    # ── Direct API ────────────────────────────────────────────────────────────

    def neuralyze(self, dry_run: bool = False) -> dict:
        """Run Neuralyzation. dry_run=True returns preview without applying."""
        return self.neuralyzer.run(dry_run=dry_run)

    def inject_context(self, topic: Optional[str] = None) -> str:
        """Return the DNA string for context injection."""
        return self.session_start(topic=topic)

    def process_session(self, events: list[Event], transcript: str = "") -> HealthReport:
        """Run the full SessionEnd pipeline."""
        return self.session_end(events=events, session_transcript=transcript)

    @property
    def health_score(self) -> int:
        return self.health.compute().health_score

    @property
    def coherence_score(self) -> int:
        return self.health.compute().coherence_score

    def diff(self) -> dict:
        """Return a summary of changes since the last session."""
        return self.store.session_diff()

    def why(self, entry_id: str) -> dict:
        """Return provenance and history for an entry."""
        return self.store.provenance(entry_id)

    def genome(self) -> str:
        """Return a compact text snapshot of the active DNA."""
        return self.store.genome_snapshot()

    def status(self) -> HealthReport:
        return self.health.compute()

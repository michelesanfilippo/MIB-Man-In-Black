from __future__ import annotations
from enum import Enum
from datetime import date
from typing import Literal, Optional
from pydantic import BaseModel, Field


class MemoryType(str, Enum):
    IDENTITY = "identity"
    VALUE = "value"
    CONSTRAINT = "constraint"
    PATTERN = "pattern"
    FACT = "fact"
    KNOWLEDGE = "knowledge"
    PREFERENCE = "preference"
    GOAL = "goal"


class SignalType(str, Enum):
    KNOWLEDGE_SIGNAL = "knowledge_signal"
    PREFERENCE_SIGNAL = "preference_signal"
    CORRECTION = "correction"
    CONFIRMATION = "confirmation"
    CONTRADICTION = "contradiction"
    GOAL_SIGNAL = "goal_signal"
    CONSTRAINT_SIGNAL = "constraint_signal"


class ConflictResolution(str, Enum):
    PENDING = "pending"
    USER_CONFIRMED = "user_confirmed"
    AUTO_RESOLVED = "auto_resolved"


class PetitionStatus(str, Enum):
    PENDING = "pending"
    RESOLVED = "resolved"
    EXPIRED = "expired"


class ArchiveReason(str, Enum):
    LOW_CONFIDENCE = "low_confidence"
    SUPERSEDED = "superseded"
    GOAL_EXPIRED = "goal_expired"
    CONFLICT_LOSER = "conflict_loser"
    OBSOLETE = "obsolete"
    SHADOW_CONFIRMED = "shadow_confirmed"
    CONSOLIDATED = "consolidated"


# Decay rates by type (λ) — higher = faster decay
DECAY_RATES: dict[MemoryType, float] = {
    MemoryType.IDENTITY:    0.000,
    MemoryType.VALUE:       0.001,
    MemoryType.CONSTRAINT:  0.010,
    MemoryType.PATTERN:     0.020,
    MemoryType.FACT:        0.010,
    MemoryType.KNOWLEDGE:   0.050,
    MemoryType.PREFERENCE:  0.050,
    MemoryType.GOAL:        0.200,
}

MAX_ACTIVE: dict[MemoryType, int] = {
    MemoryType.IDENTITY:    10,
    MemoryType.VALUE:       20,
    MemoryType.CONSTRAINT:  20,
    MemoryType.PATTERN:     40,
    MemoryType.FACT:        50,
    MemoryType.KNOWLEDGE:   100,
    MemoryType.PREFERENCE:  30,
    MemoryType.GOAL:        5,
}

CONFIDENCE_MIN: dict[MemoryType, float] = {
    MemoryType.IDENTITY:    0.70,
    MemoryType.VALUE:       0.60,
    MemoryType.CONSTRAINT:  0.65,
    MemoryType.PATTERN:     0.65,
    MemoryType.FACT:        0.55,
    MemoryType.KNOWLEDGE:   0.50,
    MemoryType.PREFERENCE:  0.45,
    MemoryType.GOAL:        0.40,
}

# Archive TTL in days
ARCHIVE_TTL: dict[MemoryType, Optional[int]] = {
    MemoryType.IDENTITY:    None,
    MemoryType.VALUE:       None,
    MemoryType.CONSTRAINT:  365,
    MemoryType.PATTERN:     None,
    MemoryType.FACT:        365,
    MemoryType.KNOWLEDGE:   180,
    MemoryType.PREFERENCE:  180,
    MemoryType.GOAL:        30,
}


class Petition(BaseModel):
    id: str
    type: Literal["conflict"] = "conflict"
    entries: list[str]           # [entry_id_a, entry_id_b]
    entry_contents: list[str]    # short labels for display (populated at creation)
    created_at: date
    sessions_open: int = 0       # incremented each session_end until resolved/expired
    status: PetitionStatus = PetitionStatus.PENDING
    resolution: Optional[str] = None  # "a" | "b" | "both" | "neither"
    resolved_at: Optional[date] = None


class ConflictRef(BaseModel):
    id: str
    content: str
    conflict_type: str
    resolution: ConflictResolution = ConflictResolution.PENDING


class MemoryEntry(BaseModel):
    schema_version: int = 1
    id: str
    type: MemoryType
    content: str
    confidence: float = Field(ge=0.0, le=1.0)
    created_at: date
    last_reinforced: date
    promotion_level_since: int = 0      # sessions at current level
    ingested_session: Optional[int] = None  # session count when entry was created; None = legacy
    protected: bool = False
    protected_by: Optional[str] = None  # "user" | "mib_auto"
    protected_since: Optional[date] = None
    protected_reason: Optional[str] = None
    sources: list[str] = Field(default_factory=list)       # event IDs
    derived_from: list[str] = Field(default_factory=list)  # entry IDs
    archived_if_sources_invalidated: bool = True
    conflicts_with: list[ConflictRef] = Field(default_factory=list)
    shadow_hold: bool = False
    polarity: Literal["positive", "negative"] = "positive"
    supersedes: list[str] = Field(default_factory=list)  # IDs of entries this one replaces


class ArchivedEntry(BaseModel):
    id: str
    original_id: str
    type: MemoryType
    content: str
    archived_at: date
    reason: ArchiveReason
    ttl_days: Optional[int]
    expires_at: Optional[date]
    session_context: str = ""
    recall_triggers: list[str] = Field(default_factory=list)
    shadow_hold: bool = False
    original_entry: Optional[MemoryEntry] = None


class Event(BaseModel):
    event_id: str
    session_id: str
    session_date: date
    turn: int
    speaker: str  # "user" | "assistant"
    raw_excerpt: str
    signal_type: SignalType
    candidate_type: MemoryType
    candidate_content: str
    candidate_confidence: float = Field(default=0.60, ge=0.0, le=1.0)
    privacy_cleared: bool = False
    polarity: Literal["positive", "negative"] = "positive"
    supersedes_hints: list[str] = Field(default_factory=list)  # content keywords of entries being replaced


class TriggerScore(BaseModel):
    growth_velocity: float = 0.0
    low_confidence_ratio: float = 0.0
    promotion_staleness: float = 0.0
    unresolved_conflicts: float = 0.0
    age_since_last_neuralyzation: float = 0.0
    total: float = 0.0
    should_fire: bool = False
    weights: dict[str, float] = Field(default_factory=lambda: {
        "growth_velocity": 0.30,
        "low_confidence_ratio": 0.25,
        "promotion_staleness": 0.20,
        "unresolved_conflicts": 0.15,
        "age_since_last_neuralyzation": 0.10,
    })


class HealthReport(BaseModel):
    health_score: int = Field(ge=0, le=100)
    coherence_score: int = Field(ge=0, le=100)
    total_active: int = 0
    total_archived: int = 0
    trigger_score: TriggerScore = Field(default_factory=TriggerScore)
    pending_conflicts: int = 0
    promotions_available: int = 0
    pending_petitions: int = 0

"""Shared Pydantic v2 models for DispatchVoice.

These are the integration contract between the core engine, the streaming
voice/Web UI layer and the simulated-caller eval suite.
"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any, Literal

from pydantic import BaseModel, Field

EntityType = Literal["driver", "load", "facility"]
FactCategory = Literal["eta", "delay", "dock", "detention", "preference", "equipment", "cancellation"]
FactStatus = Literal["active", "superseded", "cancelled"]
DocType = Literal["facility_guide", "detention_policy", "rate_confirmation", "reefer_sop"]
ToolStatus = Literal["pending_confirmation", "executed", "rejected", "error"]


def utcnow() -> datetime:
    return datetime.now(UTC)


class Driver(BaseModel):
    driver_id: str
    name: str
    phone: str = ""
    carrier: str = ""
    home_base: str = ""
    equipment: str = ""
    truck_number: str = ""
    preferred_language: str = "en"
    notes: str = ""


class Load(BaseModel):
    load_id: str
    driver_id: str
    origin: str
    destination: str
    shipper: str
    facility_id: str
    appointment_time: str
    current_eta: str | None = None
    status: str = "in_transit"
    temp_requirement: str | None = None
    detention_minutes: int = 0
    notes: str = ""
    equipment_type: str = "dry_van"


class Facility(BaseModel):
    facility_id: str
    name: str
    facility_type: str
    city: str
    address: str = ""
    hours: str = ""
    notes: str = ""


class CallEpisode(BaseModel):
    call_id: str
    driver_id: str
    load_id: str | None = None
    started_at: datetime = Field(default_factory=utcnow)
    ended_at: datetime | None = None
    summary: str | None = None
    turn_count: int = 0
    seeded: bool = False


class TurnRecord(BaseModel):
    turn_id: str
    call_id: str
    speaker: Literal["driver", "agent", "system"]
    text_spoken: str
    text_heard: str
    was_interrupted: bool = False
    barge_in_ms: int | None = None
    timestamp: datetime = Field(default_factory=utcnow)


class MemoryFact(BaseModel):
    fact_id: str
    entity_id: str
    entity_type: EntityType
    category: FactCategory
    key: str
    value: str
    status: FactStatus = "active"
    superseded_by: str | None = None
    source_call_id: str | None = None
    source_turn_id: str | None = None
    confidence: float = 1.0
    created_at: datetime = Field(default_factory=utcnow)
    updated_at: datetime = Field(default_factory=utcnow)
    valid_from: datetime | None = None
    valid_until: datetime | None = None
    evidence: str = ""


class RAGChunk(BaseModel):
    chunk_id: str
    doc_id: str
    title: str
    facility_id: str | None = None
    doc_type: DocType
    text: str
    score: float = 0.0
    source_section: str = ""
    load_id: str | None = None


class ToolCallResult(BaseModel):
    tool_name: str
    args: dict[str, Any] = Field(default_factory=dict)
    status: ToolStatus
    result: Any = None
    requires_confirmation: bool = False
    confirmation_prompt: str | None = None
    idempotency_key: str | None = None


class PendingConfirmation(BaseModel):
    confirmation_id: str
    tool_name: str
    args: dict[str, Any] = Field(default_factory=dict)
    prompt: str
    idempotency_key: str
    created_turn_id: str | None = None


class MemoryWrite(BaseModel):
    action: Literal["created", "superseded", "cancelled", "unchanged", "preference_updated"]
    fact: MemoryFact
    replaced_fact_ids: list[str] = Field(default_factory=list)
    reason: str = ""


class AgentTurnResponse(BaseModel):
    reply_text: str
    tool_calls: list[ToolCallResult] = Field(default_factory=list)
    memory_hits: list[MemoryFact] = Field(default_factory=list)
    rag_hits: list[RAGChunk] = Field(default_factory=list)
    memory_writes: list[MemoryWrite] = Field(default_factory=list)
    latency_breakdown_ms: dict[str, float] = Field(default_factory=dict)
    caller_profile_tokens: int = 0
    pending_confirmation: PendingConfirmation | None = None
    # extra context useful for the UI and eval
    turn_id: str | None = None
    call_id: str | None = None
    intent: str | None = None
    prefetch_cache_hit: bool = False
    # who decided this turn: "llm" (remote agentic brain), "deterministic" (rule policy / --llm mock)
    # or "deterministic_fallback" (remote brain errored, timed out or returned an invalid decision)
    decision_source: str = "deterministic"
    decision_detail: dict[str, Any] = Field(default_factory=dict)

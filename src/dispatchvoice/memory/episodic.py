"""Episodic memory: call episodes and raw turn transcripts (SQLite), with call summaries."""

from __future__ import annotations

import uuid
from datetime import UTC, datetime
from typing import TYPE_CHECKING

from dispatchvoice.models import CallEpisode, TurnRecord

if TYPE_CHECKING:
    from dispatchvoice.data.tms import TMSStore


def _iso(dt: datetime | str | None) -> str | None:
    if dt is None:
        return None
    return dt if isinstance(dt, str) else dt.isoformat()


class EpisodicMemory:
    def __init__(self, store: TMSStore):
        self.store = store

    def create_call(
        self,
        driver_id: str,
        load_id: str | None,
        call_id: str | None = None,
        started_at: datetime | str | None = None,
        seeded: bool = False,
    ) -> CallEpisode:
        cid = call_id or f"CALL-{uuid.uuid4().hex[:8].upper()}"
        st = _iso(started_at) or datetime.now(UTC).isoformat()
        self.store.execute(
            "INSERT INTO call_episodes(call_id, driver_id, load_id, started_at, ended_at, summary, turn_count, seeded)"
            " VALUES (?,?,?,?,NULL,NULL,0,?)",
            (cid, driver_id, load_id, st, int(seeded)),
        )
        return self.get_call(cid)  # type: ignore[return-value]

    def get_call(self, call_id: str) -> CallEpisode | None:
        r = self.store.query_one("SELECT * FROM call_episodes WHERE call_id=?", (call_id,))
        return CallEpisode(**r) if r else None

    def add_turn(
        self,
        call_id: str,
        speaker: str,
        text_spoken: str,
        text_heard: str,
        *,
        was_interrupted: bool = False,
        barge_in_ms: int | None = None,
        timestamp: datetime | str | None = None,
        turn_id: str | None = None,
    ) -> str:
        tid = turn_id or f"TURN-{uuid.uuid4().hex[:10].upper()}"
        seq = (self.store.query_one("SELECT COALESCE(MAX(seq),0) s FROM turn_records WHERE call_id=?", (call_id,)) or {"s": 0})["s"] + 1
        self.store.execute(
            "INSERT INTO turn_records(turn_id, call_id, seq, speaker, text_spoken, text_heard, was_interrupted,"
            " barge_in_ms, timestamp) VALUES (?,?,?,?,?,?,?,?,?)",
            (
                tid,
                call_id,
                seq,
                speaker,
                text_spoken,
                text_heard,
                int(was_interrupted),
                barge_in_ms,
                _iso(timestamp) or datetime.now(UTC).isoformat(),
            ),
        )
        self.store.execute("UPDATE call_episodes SET turn_count=turn_count+1 WHERE call_id=?", (call_id,))
        return tid

    def mark_interrupted(self, turn_id: str, heard_prefix: str, barge_in_ms: int | None) -> None:
        self.store.execute(
            "UPDATE turn_records SET text_heard=?, was_interrupted=1, barge_in_ms=? WHERE turn_id=?",
            (heard_prefix, barge_in_ms, turn_id),
        )

    def update_heard(self, turn_id: str, text_heard: str) -> None:
        self.store.execute("UPDATE turn_records SET text_heard=? WHERE turn_id=?", (text_heard, turn_id))

    def turns(self, call_id: str) -> list[TurnRecord]:
        return [
            TurnRecord(**r)
            for r in self.store.query(
                "SELECT turn_id, call_id, speaker, text_spoken, text_heard, was_interrupted, barge_in_ms, timestamp "
                "FROM turn_records WHERE call_id=? ORDER BY seq",
                (call_id,),
            )
        ]

    def calls_for_driver(self, driver_id: str, limit: int = 10, exclude_call_id: str | None = None) -> list[CallEpisode]:
        rows = self.store.query(
            "SELECT * FROM call_episodes WHERE driver_id=? AND call_id != ? ORDER BY started_at DESC LIMIT ?",
            (driver_id, exclude_call_id or "", limit),
        )
        return [CallEpisode(**r) for r in rows]

    def calls_for_load(self, load_id: str, limit: int = 10) -> list[CallEpisode]:
        return [
            CallEpisode(**r)
            for r in self.store.query("SELECT * FROM call_episodes WHERE load_id=? ORDER BY started_at DESC LIMIT ?", (load_id, limit))
        ]

    def end_call(self, call_id: str, summary: str | None = None, ended_at: datetime | str | None = None) -> CallEpisode:
        if summary is None:
            summary = self.summarize(call_id)
        self.store.execute(
            "UPDATE call_episodes SET ended_at=?, summary=? WHERE call_id=?",
            (_iso(ended_at) or datetime.now(UTC).isoformat(), summary, call_id),
        )
        return self.get_call(call_id)  # type: ignore[return-value]

    def summarize(self, call_id: str) -> str:
        """Deterministic extractive summary built from what was actually said and heard."""
        parts = []
        for t in self.turns(call_id):
            if t.speaker == "driver":
                parts.append(f"Driver: {t.text_spoken.strip()}")
            elif t.speaker == "agent":
                txt = t.text_heard.strip()
                if t.was_interrupted:
                    txt += " [interrupted]"
                parts.append(f"Agent: {txt}")
        return " | ".join(parts)[:700]

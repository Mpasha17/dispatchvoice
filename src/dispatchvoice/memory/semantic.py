"""Semantic temporal memory: entity facts with explicit superseding and cancellation.

Facts are never deleted. A newer value for the same (entity, category, key) marks the old
fact `superseded` with `superseded_by` pointing at the new fact; a cancellation marks it
`cancelled`. Only `active` facts are ever returned by retrieval.
"""

from __future__ import annotations

import re
import threading
import uuid
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any

from dispatchvoice.models import MemoryFact, MemoryWrite

if TYPE_CHECKING:
    from dispatchvoice.data.tms import TMSStore

SINGLE_VALUED_KEYS = {
    "eta",
    "dock",
    "delay_reason",
    "detention_claim",
    "reefer_setting",
    "reschedule_request",
    "load_status",
    "contact_method",
    "reply_style",
    "language",
    "dock_status",
}


def _iso(dt: datetime | str | None) -> str | None:
    if dt is None:
        return None
    if isinstance(dt, str):
        return dt
    return dt.isoformat()


def normalize_value(category: str, value: str) -> str:
    v = " ".join(str(value).strip().split())
    return v.upper() if category == "eta" else v.lower()


class SemanticMemory:
    def __init__(self, store: TMSStore):
        self.store = store
        self._lock = threading.RLock()

    # ---- reads -----------------------------------------------------------------
    def get(self, fact_id: str) -> MemoryFact | None:
        r = self.store.query_one("SELECT * FROM memory_facts WHERE fact_id=?", (fact_id,))
        return MemoryFact(**r) if r else None

    def active_facts(self, entity_ids: list[str] | str, categories: list[str] | None = None) -> list[MemoryFact]:
        ids = [entity_ids] if isinstance(entity_ids, str) else list(entity_ids)
        if not ids:
            return []
        q = f"SELECT * FROM memory_facts WHERE status='active' AND entity_id IN ({','.join('?' * len(ids))})"
        params: list[Any] = list(ids)
        if categories:
            q += f" AND category IN ({','.join('?' * len(categories))})"
            params += categories
        q += " ORDER BY updated_at DESC"
        return [MemoryFact(**r) for r in self.store.query(q, tuple(params))]

    def history(self, entity_ids: list[str] | str, include_active: bool = True) -> list[MemoryFact]:
        ids = [entity_ids] if isinstance(entity_ids, str) else list(entity_ids)
        if not ids:
            return []
        q = f"SELECT * FROM memory_facts WHERE entity_id IN ({','.join('?' * len(ids))})"
        if not include_active:
            q += " AND status != 'active'"
        q += " ORDER BY created_at ASC"
        return [MemoryFact(**r) for r in self.store.query(q, tuple(ids))]

    def current(self, entity_id: str, category: str, key: str) -> MemoryFact | None:
        r = self.store.query_one(
            "SELECT * FROM memory_facts WHERE entity_id=? AND category=? AND key=? AND status='active' ORDER BY created_at DESC LIMIT 1",
            (entity_id, category, key),
        )
        return MemoryFact(**r) if r else None

    def search(self, entity_ids: list[str], query: str, limit: int = 8) -> list[MemoryFact]:
        """Keyword-scored retrieval over ACTIVE facts only (stale facts are never returned)."""
        facts = self.active_facts(entity_ids)
        terms = set(_tokens(query))
        scored = []
        for f in facts:
            ft = set(_tokens(f"{f.category} {f.key.replace('_', ' ')} {f.value} {f.evidence}"))
            overlap = len(terms & ft)
            scored.append((overlap, f.updated_at, f))
        scored.sort(key=lambda x: (x[0], str(x[1])), reverse=True)
        hits = [f for s, _, f in scored if s > 0][:limit]
        for f in facts:
            if f.category in ("eta", "delay", "dock") and f not in hits and len(hits) < limit:
                hits.append(f)
        return hits

    # ---- writes ----------------------------------------------------------------
    def _insert(
        self,
        entity_id: str,
        entity_type: str,
        category: str,
        key: str,
        value: str,
        status: str,
        source_call_id: str | None,
        source_turn_id: str | None,
        confidence: float,
        at: str,
        evidence: str,
    ) -> MemoryFact:
        fid = f"FACT-{uuid.uuid4().hex[:10].upper()}"
        self.store.execute(
            "INSERT INTO memory_facts(fact_id, entity_id, entity_type, category, key, value, status, superseded_by,"
            " source_call_id, source_turn_id, confidence, created_at, updated_at, valid_from, valid_until, evidence)"
            " VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (
                fid,
                entity_id,
                entity_type,
                category,
                key,
                value,
                status,
                None,
                source_call_id,
                source_turn_id,
                confidence,
                at,
                at,
                at,
                None if status == "active" else at,
                evidence,
            ),
        )
        return self.get(fid)  # type: ignore[return-value]

    def upsert_fact(
        self,
        entity_id: str,
        entity_type: str,
        category: str,
        key: str,
        value: str,
        *,
        source_call_id: str | None = None,
        source_turn_id: str | None = None,
        confidence: float = 1.0,
        at: datetime | str | None = None,
        evidence: str = "",
    ) -> MemoryWrite:
        """Insert a fact; supersede any conflicting active fact with the same (entity, category, key)."""
        ts = _iso(at) or datetime.now(UTC).isoformat()
        with self._lock:
            existing = self.store.query(
                "SELECT * FROM memory_facts WHERE entity_id=? AND category=? AND key=? AND status='active'",
                (entity_id, category, key),
            )
            same = [e for e in existing if normalize_value(category, e["value"]) == normalize_value(category, value)]
            if same:
                return MemoryWrite(action="unchanged", fact=MemoryFact(**same[0]), reason="same value already active")
            new = self._insert(
                entity_id,
                entity_type,
                category,
                key,
                value,
                "active",
                source_call_id,
                source_turn_id,
                confidence,
                ts,
                evidence,
            )
            replaced = []
            if key in SINGLE_VALUED_KEYS:
                for e in existing:
                    self.store.execute(
                        "UPDATE memory_facts SET status='superseded', superseded_by=?, updated_at=?, valid_until=? WHERE fact_id=?",
                        (new.fact_id, ts, ts, e["fact_id"]),
                    )
                    replaced.append(e["fact_id"])
            self.store.audit(
                "memory_upsert",
                entity_type,
                entity_id,
                {"fact_id": new.fact_id, "category": category, "key": key, "value": value, "superseded": replaced},
                source_call_id,
            )
            return MemoryWrite(
                action="superseded" if replaced else "created",
                fact=new,
                replaced_fact_ids=replaced,
                reason=f"replaced {len(replaced)} older value(s)" if replaced else "new fact",
            )

    def cancel(
        self,
        entity_id: str,
        category: str,
        key: str,
        *,
        reason: str = "",
        source_call_id: str | None = None,
        source_turn_id: str | None = None,
        at: datetime | str | None = None,
        entity_type: str = "load",
    ) -> MemoryWrite | None:
        """Cancel active facts for (entity, category, key). Records a cancellation tombstone fact.

        Returns None when there is nothing active and either nothing was ever recorded for this key or the
        key is already cancelled; if the key exists only as non-cancelled history, a tombstone is written so
        later status questions can say 'cancelled'.
        """
        ts = _iso(at) or datetime.now(UTC).isoformat()
        with self._lock:
            existing = self.store.query(
                "SELECT * FROM memory_facts WHERE entity_id=? AND category=? AND key=? AND status='active'",
                (entity_id, category, key),
            )
            if not existing:
                # Nothing active: only record a tombstone when the key has history that is not already cancelled,
                # so later status questions can say 'cancelled'. Repeated cancels are no-ops (return None).
                latest = self.store.query_one(
                    "SELECT category, status FROM memory_facts WHERE entity_id=? AND ((category=? AND key=?) "
                    "OR (category='cancellation' AND key=?)) ORDER BY created_at DESC, rowid DESC LIMIT 1",
                    (entity_id, category, key, f"{category}.{key}"),
                )
                if latest is None or latest["status"] == "cancelled" or latest["category"] == "cancellation":
                    return None
            tomb = self._insert(
                entity_id,
                (existing[0]["entity_type"] if existing else entity_type) or entity_type,
                "cancellation",
                f"{category}.{key}",
                f"cancelled: {reason}" if reason else "cancelled",
                "cancelled",
                source_call_id,
                source_turn_id,
                1.0,
                ts,
                reason,
            )
            ids = []
            for e in existing:
                self.store.execute(
                    "UPDATE memory_facts SET status='cancelled', superseded_by=?, updated_at=?, valid_until=? WHERE fact_id=?",
                    (tomb.fact_id, ts, ts, e["fact_id"]),
                )
                ids.append(e["fact_id"])
            self.store.audit("memory_cancel", entity_type, entity_id, {"cancelled": ids, "tombstone": tomb.fact_id}, source_call_id)
            return MemoryWrite(action="cancelled", fact=tomb, replaced_fact_ids=ids, reason=reason or "cancelled")

    def cancelled_history(self, entity_id: str, category: str, key: str) -> list[MemoryFact]:
        """Cancelled facts and cancellation tombstones for (entity, category, key)."""
        rows = self.store.query(
            "SELECT * FROM memory_facts WHERE entity_id=? AND ((category=? AND key=? AND status='cancelled') "
            "OR (category='cancellation' AND key=?)) ORDER BY created_at",
            (entity_id, category, key, f"{category}.{key}"),
        )
        return [MemoryFact(**r) for r in rows]

    def check_invariants(self) -> list[str]:
        """Return a list of invariant violations (empty == healthy)."""
        problems = []
        rows = self.store.query(
            "SELECT entity_id, category, key, COUNT(*) c FROM memory_facts WHERE status='active' "
            "GROUP BY entity_id, category, key HAVING c > 1"
        )
        for r in rows:
            if r["key"] in SINGLE_VALUED_KEYS:
                problems.append(f"multiple active facts for {r['entity_id']}/{r['category']}/{r['key']}")
        for r in self.store.query("SELECT fact_id, superseded_by FROM memory_facts WHERE status='superseded'"):
            if not r["superseded_by"] or not self.get(r["superseded_by"]):
                problems.append(f"superseded fact {r['fact_id']} without valid superseded_by")
        return problems


_STOP = set("the a an is are was were to of and or in on at for with i me my you it this that be will i'm im we".split())


def _tokens(text: str) -> list[str]:
    return [t for t in re.findall(r"[a-z0-9:]+", text.lower()) if t not in _STOP and len(t) > 1]

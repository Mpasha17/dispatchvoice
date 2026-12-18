"""Memory harness: ties working, episodic, semantic and procedural memory together with
a preloaded caller profile, speculative retrieval while the driver is speaking, background
consolidation after the reply, and an inspector view for the UI."""

from __future__ import annotations

import asyncio
import json
import re
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any

from dispatchvoice.memory.episodic import EpisodicMemory
from dispatchvoice.memory.extraction import FactOp, extract_ops_llm, extract_ops_rules
from dispatchvoice.memory.procedural import ProceduralMemory
from dispatchvoice.memory.semantic import SemanticMemory
from dispatchvoice.models import MemoryFact, MemoryWrite, RAGChunk

if TYPE_CHECKING:
    from dispatchvoice.data.tms import TMSStore
    from dispatchvoice.rag.hybrid import HybridRAG


def estimate_tokens(text: str) -> int:
    return max(1, int(len(text) / 4) + 1) if text else 0


def _norm_prefix(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s:]", " ", text.lower())).strip()


@dataclass
class PrefetchResult:
    query: str
    driver_id: str
    load_id: str | None
    memory_hits: list[MemoryFact] = field(default_factory=list)
    rag_hits: list[RAGChunk] = field(default_factory=list)
    latency_ms: float = 0.0
    within_budget: bool = True
    created: float = field(default_factory=time.monotonic)
    index_version: int = 0
    memory_version: int = 0


class MemoryHarness:
    def __init__(
        self,
        store: TMSStore,
        rag: HybridRAG | None = None,
        *,
        memory_enabled: bool = True,
        rag_enabled: bool = True,
        prefetch_budget_ms: float = 50.0,
        llm: Any = None,
    ):
        self.store = store
        self.rag = rag
        self.memory_enabled = memory_enabled
        self.rag_enabled = rag_enabled
        self.prefetch_budget_ms = prefetch_budget_ms
        self.llm = llm
        self.semantic = SemanticMemory(store)
        self.episodic = EpisodicMemory(store)
        self.procedural = ProceduralMemory(store)
        self._profiles: dict[str, tuple[str, int, float]] = {}
        self._prefetch_cache: OrderedDict[tuple, PrefetchResult] = OrderedDict()
        self._prefetch_tasks: dict[tuple, asyncio.Task] = {}
        self._bg_tasks: set[asyncio.Task] = set()
        self.memory_version = 0
        self.prefetch_stats = {"requests": 0, "hits": 0, "misses": 0}

    # ---- entity scoping -----------------------------------------------------------
    def scope_entities(self, driver_id: str, load_id: str | None) -> tuple[list[str], str | None]:
        ids = [driver_id]
        facility_id = None
        if load_id:
            ids.append(load_id)
            load = self.store.get_load(load_id)
            if load:
                facility_id = load.facility_id
                ids.append(facility_id)
        return ids, facility_id

    # ---- caller profile -------------------------------------------------------------
    def preload_caller_profile(self, driver_id: str, load_id: str | None = None, max_tokens: int = 800) -> str:
        """Compact brief built at call start (no search on the turn path). Returns '' if memory disabled."""
        if not self.memory_enabled:
            return ""
        driver = self.store.get_driver(driver_id)
        if not driver:
            return ""
        load = self.store.get_load(load_id) if load_id else self.store.active_load_for_driver(driver_id)
        lines = [
            f"Caller: {driver.name} ({driver.driver_id}), {driver.carrier}, {driver.equipment}, "
            f"truck {driver.truck_number}, based {driver.home_base}."
        ]
        loads = self.store.loads_for_driver(driver_id, active_only=True)
        if load:
            fac = self.store.get_facility(load.facility_id)
            lines.append(
                f"Active load {load.load_id}: {load.origin} -> {load.destination}, shipper {load.shipper}, "
                f"deliver to {fac.name if fac else load.facility_id}, appt {load.appointment_time}, status {load.status}"
                + (f", temp {load.temp_requirement}" if load.temp_requirement else "")
                + (f", detention so far {load.detention_minutes} min" if load.detention_minutes else "")
                + "."
            )
        others = [x.load_id for x in loads if not load or x.load_id != load.load_id]
        if others:
            lines.append("Other open loads: " + ", ".join(others) + ".")
        ids, _ = self.scope_entities(driver_id, load.load_id if load else None)
        active = self.semantic.active_facts(ids)
        if active:
            lines.append("Current known facts (active only):")
            for f in active[:12]:
                lines.append(f"- [{f.entity_id}] {f.category}/{f.key}: {f.value}")
        hist = self.semantic.history(ids, include_active=False)
        if hist:
            lines.append("Recently superseded/cancelled (do NOT state as current):")
            for f in hist[-5:]:
                lines.append(f"- [{f.entity_id}] {f.category}/{f.key}: {f.value} ({f.status})")
        prefs = self.procedural.get_preferences(driver_id)
        if prefs:
            lines.append("Preferences: " + ", ".join(f"{k}={v}" for k, v in prefs.items()) + ".")
        eps = self.episodic.calls_for_driver(driver_id, limit=3)
        if eps:
            lines.append("Previous calls:")
            for e in eps:
                when = e.started_at.strftime("%b %d %H:%M") if e.started_at else ""
                lines.append(f"- {when} {e.load_id or ''}: {(e.summary or '')[:220]}")
        profile = "\n".join(lines)
        # trim to budget
        while estimate_tokens(profile) > max_tokens and len(lines) > 3:
            lines.pop()
            profile = "\n".join(lines)
        self._profiles[driver_id] = (profile, estimate_tokens(profile), time.monotonic())
        return profile

    def cached_profile(self, driver_id: str) -> tuple[str, int]:
        p = self._profiles.get(driver_id)
        return (p[0], p[1]) if p else ("", 0)

    # ---- retrieval ------------------------------------------------------------------
    def retrieve(self, query: str, driver_id: str, load_id: str | None, top_k_rag: int = 6) -> tuple[list[MemoryFact], list[RAGChunk]]:
        mem: list[MemoryFact] = []
        rag: list[RAGChunk] = []
        ids, facility_id = self.scope_entities(driver_id, load_id)
        if self.memory_enabled:
            mem = self.semantic.search(ids, query)
        if self.rag_enabled and self.rag is not None:
            rag = self.rag.search(query, facility_id=facility_id, load_id=load_id, top_k=top_k_rag)
        return mem, rag

    def _cache_key(self, prefix: str, driver_id: str, load_id: str | None) -> tuple:
        return (driver_id, load_id, prefix, self.memory_enabled, self.rag_enabled)

    async def speculative_prefetch(
        self, partial_transcript: str, driver_id: str, load_id: str | None = None, budget_ms: float | None = None
    ) -> PrefetchResult:
        """Run while the driver is still speaking. Results are cached by normalized transcript prefix."""
        budget = budget_ms or self.prefetch_budget_ms
        prefix = _norm_prefix(partial_transcript)
        key = self._cache_key(prefix, driver_id, load_id)
        cached = self._prefetch_cache.get(key)
        if cached is not None and cached.memory_version == self.memory_version:
            self._prefetch_cache.move_to_end(key)
            return cached
        t0 = time.perf_counter()
        if load_id is None:
            ld = self.store.active_load_for_driver(driver_id)
            load_id = ld.load_id if ld else None
        mem, rag = await asyncio.to_thread(self.retrieve, partial_transcript, driver_id, load_id)
        dt = (time.perf_counter() - t0) * 1000
        res = PrefetchResult(
            query=partial_transcript,
            driver_id=driver_id,
            load_id=load_id,
            memory_hits=mem,
            rag_hits=rag,
            latency_ms=dt,
            within_budget=dt <= budget,
            index_version=self.rag.index_version if self.rag else 0,
            memory_version=self.memory_version,
        )
        self._prefetch_cache[key] = res
        while len(self._prefetch_cache) > 256:
            self._prefetch_cache.popitem(last=False)
        self._trace(None, driver_id, load_id, "prefetch", partial_transcript, dt, False, mem, rag)
        return res

    def start_prefetch(self, partial_transcript: str, driver_id: str, load_id: str | None) -> asyncio.Task:
        """Fire-and-forget prefetch (used by on_partial_transcript)."""
        prefix = _norm_prefix(partial_transcript)
        key = self._cache_key(prefix, driver_id, load_id)
        task = self._prefetch_tasks.get(key)
        if task is None or task.done():
            task = asyncio.ensure_future(self.speculative_prefetch(partial_transcript, driver_id, load_id))
            self._prefetch_tasks[key] = task
        return task

    async def get_retrieval(self, text: str, driver_id: str, load_id: str | None) -> tuple[list[MemoryFact], list[RAGChunk], bool, float]:
        """Final-turn retrieval: reuse a prefetch for this transcript (or its longest cached prefix)."""
        self.prefetch_stats["requests"] += 1
        t0 = time.perf_counter()
        final = _norm_prefix(text)
        best: PrefetchResult | None = None
        best_len = -1
        for (d, ld, prefix, me, re_), res in self._prefetch_cache.items():
            if d != driver_id or ld != load_id or me != self.memory_enabled or re_ != self.rag_enabled:
                continue
            if res.memory_version != self.memory_version or not prefix:
                continue
            if (final == prefix or final.startswith(prefix + " ")) and len(prefix) > best_len:
                best, best_len = res, len(prefix)
        # wait briefly for an in-flight prefetch of the exact text
        task = self._prefetch_tasks.get(self._cache_key(final, driver_id, load_id))
        if best is None and task is not None and not task.done():
            try:
                best = await asyncio.wait_for(asyncio.shield(task), timeout=self.prefetch_budget_ms / 1000)
            except Exception:
                best = None
        if best is not None and best_len >= max(1, int(len(final) * 0.6)) or (best is not None and best_len == len(final)):
            self.prefetch_stats["hits"] += 1
            dt = (time.perf_counter() - t0) * 1000
            self._trace(None, driver_id, load_id, "turn", text, dt, True, best.memory_hits, best.rag_hits)
            return list(best.memory_hits), list(best.rag_hits), True, dt
        self.prefetch_stats["misses"] += 1
        mem, rag = await asyncio.to_thread(self.retrieve, text, driver_id, load_id)
        dt = (time.perf_counter() - t0) * 1000
        self._trace(None, driver_id, load_id, "turn", text, dt, False, mem, rag)
        return mem, rag, False, dt

    def _trace(
        self,
        call_id: str | None,
        driver_id: str,
        load_id: str | None,
        kind: str,
        query: str,
        latency: float,
        cache_hit: bool,
        mem: list[MemoryFact],
        rag: list[RAGChunk],
    ) -> None:
        try:
            self.store.execute(
                "INSERT INTO retrieval_traces(ts, call_id, driver_id, load_id, kind, query, latency_ms, cache_hit, results)"
                " VALUES (?,?,?,?,?,?,?,?,?)",
                (
                    datetime.now(UTC).isoformat(),
                    call_id,
                    driver_id,
                    load_id,
                    kind,
                    query[:300],
                    round(latency, 3),
                    int(cache_hit),
                    json.dumps(
                        {
                            "memory": [f"{f.category}/{f.key}={f.value}" for f in mem],
                            "rag": [c.source_section for c in rag],
                        }
                    ),
                ),
            )
        except Exception:
            pass

    # ---- consolidation ------------------------------------------------------------------
    def resolve_ops(self, ops: list[FactOp], driver_id: str, load_id: str | None) -> list[tuple[FactOp, str, str]]:
        out = []
        facility_id = None
        if load_id:
            ld = self.store.get_load(load_id)
            facility_id = ld.facility_id if ld else None
        for op in ops:
            if op.entity_id:
                out.append((op, op.entity_id, op.entity_type))
            elif op.entity_type == "driver":
                out.append((op, driver_id, "driver"))
            elif op.entity_type == "facility" and facility_id:
                out.append((op, facility_id, "facility"))
            elif load_id:
                out.append((op, load_id, "load"))
        return out

    def apply_ops(
        self, ops: list[FactOp], driver_id: str, load_id: str | None, call_id: str | None, turn_id: str | None
    ) -> list[MemoryWrite]:
        writes: list[MemoryWrite] = []
        for op, eid, etype in self.resolve_ops(ops, driver_id, load_id):
            if op.category == "preference" and op.op == "upsert":
                self.procedural.record_preference(driver_id, op.key, op.value, op.confidence)
            if op.op == "cancel":
                w = self.semantic.cancel(
                    eid,
                    op.category,
                    op.key,
                    reason=op.evidence[:200],
                    source_call_id=call_id,
                    source_turn_id=turn_id,
                    entity_type=etype,
                )
                if w:
                    writes.append(w)
                continue
            w = self.semantic.upsert_fact(
                eid,
                etype,
                op.category,
                op.key,
                op.value,
                source_call_id=call_id,
                source_turn_id=turn_id,
                confidence=op.confidence,
                evidence=op.evidence[:300],
            )
            writes.append(w)
            if op.category == "eta" and etype == "load" and w.action != "unchanged":
                self.store.update_load(eid, current_eta=op.value)
        if writes:
            self.memory_version += 1
        return writes

    def consolidate_turn(
        self,
        driver_text: str,
        driver_id: str,
        load_id: str | None,
        call_id: str | None,
        turn_id: str | None,
        extra_ops: list[FactOp] | None = None,
        skip_keys: set[tuple[str, str]] | None = None,
    ) -> list[MemoryWrite]:
        if not self.memory_enabled:
            return []
        ops = extract_ops_rules(driver_text)
        if extra_ops:
            ops = ops + extra_ops
        if skip_keys:
            # the LLM brain already wrote these (category, key) facts this turn; don't let regex
            # extraction overwrite them (e.g. "quarter to five" misread by rules as 5:00 PM)
            ops = [o for o in ops if (o.category, o.key) not in skip_keys]
        return self.apply_ops(ops, driver_id, load_id, call_id, turn_id)

    def consolidate_turn_async(
        self,
        driver_text: str,
        driver_id: str,
        load_id: str | None,
        call_id: str | None,
        turn_id: str | None,
        use_llm: bool = False,
        skip_keys: set[tuple[str, str]] | None = None,
    ) -> asyncio.Task:
        """Schedule background extraction + writes AFTER the reply is emitted. Never blocks the voice path."""

        async def _run() -> list[MemoryWrite]:
            extra: list[FactOp] = []
            if use_llm and self.llm is not None and getattr(self.llm, "is_remote", False):
                llm_ops = await extract_ops_llm(driver_text, self.llm)
                rule_keys = {(o.category, o.key) for o in extract_ops_rules(driver_text)}
                extra = [o for o in llm_ops if (o.category, o.key) not in rule_keys and o.op == "upsert"]
            return await asyncio.to_thread(
                self.consolidate_turn, driver_text, driver_id, load_id, call_id, turn_id, extra, skip_keys
            )

        task = asyncio.ensure_future(_run())
        self._bg_tasks.add(task)
        task.add_done_callback(self._bg_tasks.discard)
        return task

    async def wait_for_consolidation(self, timeout: float = 10.0) -> None:
        pending = [t for t in self._bg_tasks if not t.done()]
        if pending:
            await asyncio.wait(pending, timeout=timeout)

    # ---- inspector ---------------------------------------------------------------------
    def inspect_memory(self, driver_id: str, load_id: str | None = None) -> dict[str, Any]:
        if load_id is None:
            ld = self.store.active_load_for_driver(driver_id)
            load_id = ld.load_id if ld else None
        ids, facility_id = self.scope_entities(driver_id, load_id)
        driver = self.store.get_driver(driver_id)
        load = self.store.get_load(load_id) if load_id else None
        active = self.semantic.active_facts(ids)
        history = self.semantic.history(ids, include_active=False)
        episodes = []
        for e in self.episodic.calls_for_driver(driver_id, limit=10):
            d = e.model_dump(mode="json")
            d["turns"] = [t.model_dump(mode="json") for t in self.episodic.turns(e.call_id)]
            episodes.append(d)
        traces = self.store.query(
            "SELECT ts, kind, query, latency_ms, cache_hit, results FROM retrieval_traces WHERE driver_id=? "
            "ORDER BY trace_id DESC LIMIT 15",
            (driver_id,),
        )
        for t in traces:
            t["results"] = json.loads(t["results"] or "{}")
            t["cache_hit"] = bool(t["cache_hit"])
        nodes = [{"id": driver_id, "type": "driver", "label": driver.name if driver else driver_id}]
        if load:
            nodes.append({"id": load.load_id, "type": "load", "label": f"{load.load_id} {load.origin} -> {load.destination}"})
        if facility_id:
            fac = self.store.get_facility(facility_id)
            nodes.append({"id": facility_id, "type": "facility", "label": fac.name if fac else facility_id})
        edges = []
        if load:
            edges.append({"source": driver_id, "target": load.load_id, "rel": "drives"})
            edges.append({"source": load.load_id, "target": load.facility_id, "rel": "delivers_to"})
        for f in active + history:
            nodes.append(
                {
                    "id": f.fact_id,
                    "type": "fact",
                    "label": f"{f.key}: {f.value}",
                    "status": f.status,
                    "category": f.category,
                }
            )
            edges.append({"source": f.entity_id, "target": f.fact_id, "rel": "has_fact"})
            if f.superseded_by:
                edges.append({"source": f.fact_id, "target": f.superseded_by, "rel": f.status + "_by"})
        prof, ptok = self.cached_profile(driver_id)
        return {
            "driver": driver.model_dump() if driver else None,
            "load": load.model_dump() if load else None,
            "facility_id": facility_id,
            "memory_enabled": self.memory_enabled,
            "rag_enabled": self.rag_enabled,
            "active_facts": [f.model_dump(mode="json") for f in active],
            "superseded_history": [f.model_dump(mode="json") for f in history],
            "episodes": episodes,
            "preferences": self.procedural.get_preferences_detailed(driver_id),
            "caller_profile": prof,
            "caller_profile_tokens": ptok,
            "recent_retrieval_traces": traces,
            "graph": {"nodes": nodes, "edges": edges},
            "invariants_ok": not self.semantic.check_invariants(),
            "prefetch_stats": dict(self.prefetch_stats),
        }

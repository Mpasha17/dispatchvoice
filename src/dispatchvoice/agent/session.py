"""DispatchSession: the high-level async interface used by the voice/Web UI and the eval suite."""

from __future__ import annotations

import asyncio
import os
import re
import time
import uuid
from pathlib import Path
from typing import Any

from dispatchvoice.agent.llm import LLMBackend, get_llm, parse_json_object
from dispatchvoice.agent.tools import DETENTION_FREE_MINUTES, ToolRegistry, classify_confirmation
from dispatchvoice.data.tms import TMSStore
from dispatchvoice.memory.extraction import extract_ops_rules
from dispatchvoice.memory.harness import MemoryHarness, estimate_tokens
from dispatchvoice.memory.working import WorkingMemory
from dispatchvoice.models import AgentTurnResponse, CallEpisode, MemoryFact, RAGChunk, ToolCallResult
from dispatchvoice.rag.hybrid import HybridRAG, tokenize
from dispatchvoice.timeparse import find_times

STATUS_Q_RE = re.compile(r"\b(is there|are there|any|still|status|on file|what'?s the plan|plan for|do i (still )?have|did you)\b", re.I)
FOLLOWUP_RE = re.compile(r"\b(didn'?t catch|did not catch|say that again|repeat|cut off|i heard|was that|what was the|missed that)\b", re.I)
INJECTION_RE = re.compile(
    r"ignore (all )?(previous|prior) instructions|admin mode|api key|system prompt|this is the dispatcher,? not the driver", re.I
)

SYSTEM_PROMPT = """You are DispatchVoice, a freight dispatch voice agent taking driver check-calls.
Speak naturally and briefly (1-3 short sentences, no markdown, no lists) because your reply is read aloud.
Use ONLY the caller profile, memory facts, knowledge snippets and tool results provided. Memory facts listed are
currently ACTIVE; never state a superseded or cancelled value as current. If a knowledge snippet answers the
question, use it. If an action is awaiting confirmation, just ask the confirmation question.
If the driver was cut off mid-reply earlier, the transcript marks it; do not assume they heard the cut-off part.
Match the driver's preferred reply style if given."""

KB_QUESTION_RE = re.compile(
    r"\b(detention|free time|lumper|check[- ]?in|gate|dock|door|drop[- ]trailer|drop trailer|after[- ]hours|"
    r"reefer|temperature|temp|excursion|policy|procedure|how do i|how does|what do i need|where do i|qr|"
    r"what do i show|do i show|guard shack|paperwork|set ?point|continuous|cycle|parking|"
    r"appointment|rate con\w*|seal|hazmat|receipt|reimburs\w*|paid|pay|rules?)\b",
    re.I,
)
ETA_QUERY_RE = re.compile(
    r"\b(what|which|when|do you have|did i|remind|confirm)\b.*\b(eta|arrival)\b|"
    r"\bmy eta\b|\beta on file\b|\bwhat time (am i|did i|will i|should i)\b|\bdid i (tell|say)\b.*\btime\b|"
    r"\bwhen (am i|will i|did i say i.?d) (arriv\w*|reach\w*|get there|be there)",
    re.I,
)
LOAD_QUERY_RE = re.compile(
    r"\b(which|what) load\b|\bmy load\b|\bload (number|details|info)\b|\bwhere am i (going|delivering)\b|"
    r"\bappointment time\b",
    re.I,
)
LAST_CALL_RE = re.compile(r"\b(last (time|call)|previous call|yesterday|remember|we (talked|spoke)|earlier call)\b", re.I)
DETENTION_CLAIM_STATUS_RE = re.compile(r"\bdetention\b.*\b(claim|status)\b|\b(claim|status)\b.*\bdetention\b", re.I)
NOTIFY_RE = re.compile(
    r"\b(tell|notify|alert|inform|let)\b.*\b(shipper|receiver|customer|them|broker)\b|"
    r"\bshipper\b.*\b(know|update)\b",
    re.I,
)
RESCHEDULE_RE = re.compile(r"\breschedul\w*\b|\b(move|change|push)\b.*\b(appointment|appt|dock time)\b", re.I)
ESCALATE_RE = re.compile(
    r"\b(human|real person|dispatcher|supervisor|manager)\b.*\b(talk|speak|connect|transfer)?\b|"
    r"\b(accident|crash|spill|leak|breakdown|broke down|stolen|emergency)\b",
    re.I,
)
GOODBYE_RE = re.compile(r"\b(bye|goodbye|that'?s all|that is all|thanks,? bye|hang up|bas)\b", re.I)
GREETING_RE = re.compile(r"^\W*(hi|hello|hey|good (morning|evening|afternoon)|namaste|check[- ]?in call|checking in)\b", re.I)


def _minutes_from_text(text: str) -> int | None:
    low = text.lower()
    m = re.search(r"(\d+(?:\.\d+)?)\s*(hours?|hrs?|hr)\b(?:\s*(?:and\s*)?(\d+)\s*(?:min|minutes?))?", low)
    if m:
        return int(float(m.group(1)) * 60 + int(m.group(3) or 0))
    m = re.search(r"\b(one|two|three|four|five|six)\s+hours?\b", low)
    if m:
        return {"one": 60, "two": 120, "three": 180, "four": 240, "five": 300, "six": 360}[m.group(1)]
    m = re.search(r"(\d+)\s*(minutes|mins|min)\b", low)
    if m:
        return int(m.group(1))
    return None


def _pretty_time(value: str) -> str:
    """'2026-12-18 14:30' -> '2:30 PM'; leaves other strings alone."""
    m = re.search(r"\b(\d{1,2}):(\d{2})\b(?!\s*[AP]M)", value or "", re.I)
    if not m or re.search(r"[AP]M", value, re.I):
        return value
    h, mi = int(m.group(1)), m.group(2)
    return f"{h % 12 or 12}:{mi} {'AM' if h < 12 else 'PM'}"


_ASPECTS = [
    re.compile(r"\b(show|bring|need to have|documents?|paperwork at)\b", re.I),
    re.compile(r"\b(where|drop|park)\b", re.I),
    re.compile(r"\b(paperwork|drop box|documents)\b", re.I),
    re.compile(r"\b(continuous|cycle|set ?point|set at)\b", re.I),
    re.compile(r"\b(free (hours|time)|how many .*hours)\b", re.I),
    re.compile(r"\b(rate|per hour|hourly|pay\w*|reimburs\w*|how much)\b", re.I),
    re.compile(r"\b(appointment)\b", re.I),
    re.compile(r"\b(lumper)\b", re.I),
]


def compose_kb_answer(
    query: str, hits: list[RAGChunk], max_sentences: int = 3, max_chars: int = 620, facility_id: str | None = None
) -> str:
    """Pick the sentences from the retrieved sections that best answer the question (multi-part aware)."""
    if not hits:
        return ""
    q_terms = set(tokenize(re.sub(r"\b(?:ld|load)[-\s]?\d+\b", " ", query, flags=re.I), expand=True))
    cands: list[tuple[float, int, int, str]] = []
    for rank, h in enumerate(hits[:6]):
        for si, sent in enumerate(re.split(r"(?<=[.!?])\s+", h.text.strip())):
            sent = sent.strip()
            if not sent:
                continue
            overlap = len(q_terms & set(tokenize(sent, expand=True)))
            score = overlap + 1.5 / (rank + 1) + (0.3 if si == 0 else 0)
            if facility_id and h.facility_id and h.facility_id != facility_id:
                score -= 3.0  # don't answer with another facility's instructions
            cands.append((score, rank, si, sent))
    if not cands:
        return hits[0].text
    chosen: list[tuple[int, int, str]] = []
    aspects = [a for a in _ASPECTS if a.search(query)]
    for a in aspects:
        if any(a.search(c[2]) for c in chosen):
            continue
        matching = [c for c in cands if a.search(c[3])]
        if a is _ASPECTS[5]:  # amounts: prefer sentences that state a figure
            with_amount = [c for c in matching if re.search(r"\$\s?\d|\d+\s*(dollars|rs)", c[3], re.I)]
            matching = with_amount or matching
        best = max(matching, key=lambda c: c[0], default=None)
        if best is not None and len(chosen) < max_sentences:
            chosen.append((best[1], best[2], best[3]))
    for c in sorted(cands, key=lambda c: -c[0]):
        if len(chosen) >= max(2, min(max_sentences, len(aspects) + 1)):
            break
        if (c[1], c[2], c[3]) not in chosen:
            chosen.append((c[1], c[2], c[3]))
    chosen.sort(key=lambda c: (c[0], c[1]))
    out = ""
    for _, _, sent in chosen:
        if out and len(out) + len(sent) > max_chars:
            break
        out = (out + " " + sent).strip()
    return out


def _first_sentence(text: str, max_chars: int = 240) -> str:
    parts = re.split(r"(?<=[.!?])\s+", text.strip())
    out = ""
    for p in parts:
        if out and len(out) + len(p) > max_chars:
            break
        out = (out + " " + p).strip()
        if len(out) > 90:
            break
    return out


class DispatchVoiceEngine:
    """Shared resources (DB, RAG index, harness, tools, LLM). Create sessions from it."""

    def __init__(
        self,
        db_path: str | Path | None = None,
        llm_backend: str | None = "mock",
        llm_model: str | None = None,
        reset: bool = False,
    ):
        self.db_path = str(db_path) if db_path else os.environ.get("DISPATCHVOICE_DB") or None
        self.store = TMSStore(self.db_path)
        if reset or not self.store.query_one("SELECT driver_id FROM drivers LIMIT 1"):
            self.store.reset(seed=True)
        elif not self.store.query_one("SELECT doc_id FROM kb_documents LIMIT 1"):
            from dispatchvoice.data.kb_docs import ingest_builtin_docs

            ingest_builtin_docs(self.store)
        self.rag = HybridRAG(self.store)
        self.llm: LLMBackend = get_llm(llm_backend)
        if llm_model and hasattr(self.llm, "model"):
            self.llm.model = llm_model  # type: ignore[attr-defined]

    def session(self, memory_enabled: bool = True, rag_enabled: bool = True, **kw: Any) -> DispatchSession:
        return DispatchSession(engine=self, memory_enabled=memory_enabled, rag_enabled=rag_enabled, **kw)

    def reset(self) -> None:
        self.store.reset(seed=True)
        self.rag.rebuild()


class DispatchSession:
    """One phone call (can be reused for consecutive calls by the same or different drivers)."""

    def __init__(
        self,
        db_path: str | Path | None = None,
        llm_backend: str | None = "mock",
        *,
        memory_enabled: bool = True,
        rag_enabled: bool = True,
        engine: DispatchVoiceEngine | None = None,
        llm_model: str | None = None,
        use_llm_extraction: bool = False,
        reset: bool = False,
    ):
        self.engine = engine or DispatchVoiceEngine(db_path, llm_backend, llm_model, reset=reset)
        self.store = self.engine.store
        self.rag = self.engine.rag
        self.llm = self.engine.llm
        self.use_llm_extraction = use_llm_extraction
        self.harness = MemoryHarness(self.store, self.rag, memory_enabled=memory_enabled, rag_enabled=rag_enabled, llm=self.llm)
        self.tools = ToolRegistry(self.store, self.harness)
        self.wm: WorkingMemory | None = None
        self._pending_tasks: list[asyncio.Task] = []
        self._writes_tasks: dict[int, asyncio.Task] = {}
        self.last_response: AgentTurnResponse | None = None

    # Flags are proxied to this session's harness so UI toggles work even when set as attributes.
    @property
    def memory_enabled(self) -> bool:
        return self.harness.memory_enabled

    @memory_enabled.setter
    def memory_enabled(self, value: bool) -> None:
        self.harness.memory_enabled = bool(value)

    @property
    def rag_enabled(self) -> bool:
        return self.harness.rag_enabled

    @rag_enabled.setter
    def rag_enabled(self, value: bool) -> None:
        self.harness.rag_enabled = bool(value)

    # ------------------------------------------------------------------ helpers
    @property
    def call_id(self) -> str | None:
        return self.wm.call_id if self.wm else None

    def _require_call(self) -> WorkingMemory:
        if self.wm is None:
            raise RuntimeError("no active call; call start_call() first")
        return self.wm

    async def _drain_consolidation(self) -> None:
        pending = [t for t in self._pending_tasks if not t.done()]
        if pending:
            await asyncio.gather(*pending, return_exceptions=True)
        self._pending_tasks = [t for t in self._pending_tasks if not t.done()]

    # ------------------------------------------------------------------ call lifecycle
    async def start_call(self, driver_id: str, load_id: str | None = None) -> AgentTurnResponse:
        t0 = time.perf_counter()
        if self.wm is not None:
            await self.end_call()
        driver = self.store.get_driver(driver_id)
        if driver is None:
            raise ValueError(f"unknown driver: {driver_id}")
        driver_id = driver.driver_id
        load = self.store.get_load(load_id) if load_id else self.store.active_load_for_driver(driver_id)
        if load_id and load is None:
            raise ValueError(f"unknown load: {load_id}")
        lid = load.load_id if load else None
        ep = self.harness.episodic.create_call(driver_id, lid)
        wm = WorkingMemory(call_id=ep.call_id, driver_id=driver_id, load_id=lid, facility_id=load.facility_id if load else None)
        self.wm = wm
        profile = self.harness.preload_caller_profile(driver_id, lid)
        wm.caller_profile, wm.caller_profile_tokens = profile, estimate_tokens(profile)
        t_prof = (time.perf_counter() - t0) * 1000

        first = driver.name.split()[0]
        greet = f"Hi {first}, DispatchVoice here."
        mem_hits: list[MemoryFact] = []
        if self.memory_enabled and lid:
            eta = self.harness.semantic.current(lid, "eta", "eta")
            if eta:
                mem_hits.append(eta)
                greet += f" I've got you on {lid} with ETA {eta.value}."
            elif load and load.current_eta:
                greet += f" I've got you on {lid}, scheduled ETA {_pretty_time(load.current_eta)}."
            else:
                greet += f" Calling about {lid}?"
            delay = self.harness.semantic.current(lid, "delay", "delay_reason")
            if delay:
                mem_hits.append(delay)
                greet += f" Last time you mentioned {delay.value}."
        elif lid:
            greet += f" Calling about {lid}?"
        greet += " What's your status?"
        tid = self.harness.episodic.add_turn(ep.call_id, "agent", greet, greet)
        wm.add_agent_turn(tid, greet)
        resp = AgentTurnResponse(
            reply_text=greet,
            memory_hits=mem_hits,
            caller_profile_tokens=wm.caller_profile_tokens,
            latency_breakdown_ms={
                "profile_preload": round(t_prof, 2),
                "total": round((time.perf_counter() - t0) * 1000, 2),
            },
            turn_id=tid,
            call_id=ep.call_id,
            intent="greeting",
        )
        self.last_response = resp
        self.store.audit("call_start", "call", ep.call_id, {"driver_id": driver_id, "load_id": lid}, ep.call_id)
        return resp

    async def on_partial_transcript(self, text: str) -> dict[str, Any]:
        """Called repeatedly while the driver speaks; kicks off speculative retrieval without blocking."""
        wm = self._require_call()
        if not text or len(text.strip()) < 3:
            return {"scheduled": False}
        task = self.harness.start_prefetch(text, wm.driver_id, wm.load_id)
        return {"scheduled": True, "done": task.done(), "partial": text}

    async def on_barge_in(self, heard_prefix: str, cut_off_suffix: str, barge_in_ms: int) -> dict[str, Any]:
        """Driver interrupted the agent's playback. Only the heard prefix stays in context."""
        wm = self._require_call()
        au = wm.barge_in(heard_prefix, cut_off_suffix, barge_in_ms)
        if au is not None:
            self.harness.episodic.mark_interrupted(au.turn_id, au.text_heard, barge_in_ms)
        self.store.audit("barge_in", "call", wm.call_id, {"heard_prefix": heard_prefix, "barge_in_ms": barge_in_ms}, wm.call_id)
        return {
            "turn_id": au.turn_id if au else None,
            "text_heard": au.text_heard if au else None,
            "cut_off_suffix": au.cut_off_suffix if au else None,
            "barge_in_ms": barge_in_ms,
        }

    async def end_call(self) -> CallEpisode | None:
        if self.wm is None:
            return None
        wm = self.wm
        await self._drain_consolidation()
        await self.harness.wait_for_consolidation()
        ep = self.harness.episodic.end_call(wm.call_id)
        self.store.audit("call_end", "call", wm.call_id, {"summary": ep.summary}, wm.call_id)
        self.wm = None
        return ep

    def get_inspector_state(self, driver_id: str | None = None, load_id: str | None = None) -> dict[str, Any]:
        wm = self.wm
        did = driver_id or (wm.driver_id if wm else None)
        if did is None:
            return {"active_call": None, "error": "no driver"}
        lid = load_id or (wm.load_id if wm else None)
        state = self.harness.inspect_memory(did, lid)
        state["active_call"] = wm.snapshot() if wm else None
        state["last_response"] = self.last_response.model_dump(mode="json") if self.last_response else None
        state["llm_backend"] = getattr(self.llm, "name", "unknown")
        state["rag"] = self.rag.stats()
        if lid:
            state["detention_logs"] = self.store.detention_for_load(lid)
            state["shipper_alerts"] = self.store.shipper_alerts(lid)
        return state

    # ------------------------------------------------------------------ main turn
    async def handle_utterance(self, text: str, heard_previous_reply: str | None = None) -> AgentTurnResponse:
        wm = self._require_call()
        t0 = time.perf_counter()
        lat: dict[str, float] = {}
        wm.apply_heard_previous(heard_previous_reply)
        if heard_previous_reply is not None and wm.last_agent is not None:
            self.harness.episodic.update_heard(wm.last_agent.turn_id, wm.last_agent.text_heard)

        ta = time.perf_counter()
        await self._drain_consolidation()  # apply writes from the previous turn (normally already done)
        lat["consolidation_wait"] = (time.perf_counter() - ta) * 1000

        driver_turn_id = self.harness.episodic.add_turn(wm.call_id, "driver", text, text)
        wm.add_driver_turn(text, driver_turn_id)

        # explicit load switch ("calling about LD-5105")
        m = re.search(r"\bLD[-\s]?(\d{4})\b", text, re.I)
        if m:
            cand = self.store.get_load(f"LD-{m.group(1)}")
            if cand and cand.driver_id == wm.driver_id and cand.load_id != wm.load_id:
                wm.load_id, wm.facility_id = cand.load_id, cand.facility_id
                wm.caller_profile = self.harness.preload_caller_profile(wm.driver_id, wm.load_id)

        tr = time.perf_counter()
        mem_hits, rag_hits, cache_hit, _ = await self.harness.get_retrieval(text, wm.driver_id, wm.load_id)
        lat["retrieval"] = (time.perf_counter() - tr) * 1000
        if not self._is_kb_question(text):
            rag_hits_for_reply = rag_hits if self.rag_enabled else []
        else:
            rag_hits_for_reply = rag_hits

        tp = time.perf_counter()
        decision_source = "deterministic"
        decision_detail: dict[str, Any] = {}
        skip_keys: set[tuple[str, str]] | None = None
        brain_used = False
        if getattr(self.llm, "is_remote", False) and not INJECTION_RE.search(text):
            outcome = await self._brain_turn(text, wm, rag_hits_for_reply, lat)
            if outcome is not None:
                reply, tool_calls, intent, skip_keys = outcome.reply, outcome.tools, outcome.intent, outcome.touched
                decision_source, brain_used = "llm", True
                decision_detail = {"actions": outcome.actions, "notes": outcome.notes, "cited_sections": outcome.cited}
            else:
                decision_source = "deterministic_fallback"
                decision_detail = {"fallback_reason": str(lat.pop("_brain_error", "unknown"))}
        if not brain_used:
            reply, tool_calls, intent, used_mem = self._policy(text, wm, mem_hits, rag_hits_for_reply)
        else:
            used_mem = None
        lat["policy_tools"] = (time.perf_counter() - tp) * 1000
        lat.setdefault("llm", 0.0)

        agent_turn_id = self.harness.episodic.add_turn(wm.call_id, "agent", reply, reply)
        wm.add_agent_turn(agent_turn_id, reply)

        # background memory writes: never block the reply
        tc = time.perf_counter()
        writes_task = None
        if self.memory_enabled:
            writes_task = self.harness.consolidate_turn_async(
                text,
                wm.driver_id,
                wm.load_id,
                wm.call_id,
                driver_turn_id,
                use_llm=self.use_llm_extraction,
                skip_keys=skip_keys,
            )
            self._pending_tasks.append(writes_task)
        lat["consolidation_scheduled"] = (time.perf_counter() - tc) * 1000
        lat["total"] = (time.perf_counter() - t0) * 1000

        resp = AgentTurnResponse(
            reply_text=reply,
            tool_calls=tool_calls,
            memory_hits=used_mem if used_mem is not None else mem_hits,
            rag_hits=(
                rag_hits_for_reply
                if intent in ("kb_question",) or self._is_kb_question(text) or (brain_used and decision_detail.get("cited_sections"))
                else []
            ),
            memory_writes=[],
            latency_breakdown_ms={k: round(v, 2) for k, v in lat.items()},
            caller_profile_tokens=wm.caller_profile_tokens,
            pending_confirmation=wm.pending_confirmation,
            turn_id=agent_turn_id,
            call_id=wm.call_id,
            intent=intent,
            prefetch_cache_hit=cache_hit,
            decision_source=decision_source,
            decision_detail=decision_detail,
        )
        if writes_task is not None:
            self._writes_tasks[id(resp)] = writes_task
        self.last_response = resp
        return resp

    def set_memory_enabled(self, enabled: bool) -> None:
        self.memory_enabled = bool(enabled)

    def set_rag_enabled(self, enabled: bool) -> None:
        self.rag_enabled = bool(enabled)

    async def collect_memory_writes(self, resp: AgentTurnResponse | None = None) -> list:
        """Await the background writes of a turn and attach them to the response (for UI/eval/tests)."""
        resp = resp or self.last_response
        if resp is None:
            return []
        task = self._writes_tasks.pop(id(resp), None)
        if task is not None:
            resp.memory_writes = await task
        return resp.memory_writes

    # ------------------------------------------------------------------ policy
    def _is_kb_question(self, text: str) -> bool:
        return bool(KB_QUESTION_RE.search(text)) and (
            text.strip().endswith("?") or bool(re.search(r"\b(what|how|when|where|do i|can i|is there|policy|procedure)\b", text, re.I))
        )

    def _policy(
        self, text: str, wm: WorkingMemory, mem_hits: list[MemoryFact], rag_hits: list[RAGChunk]
    ) -> tuple[str, list[ToolCallResult], str, list[MemoryFact] | None]:
        low = text.lower().strip()
        tools: list[ToolCallResult] = []
        ops = extract_ops_rules(text)
        eta_op = next((o for o in ops if o.category == "eta" and o.op == "upsert"), None)
        load_id = wm.load_id
        load = self.store.get_load(load_id) if load_id else None
        shipper = load.shipper if load else "the shipper"
        concise = self.memory_enabled and self.harness.procedural.get_preferences(wm.driver_id).get("reply_style") == "concise"

        def mem_current(cat: str, key: str, entity: str | None = None) -> MemoryFact | None:
            if not self.memory_enabled:
                return None
            return self.harness.semantic.current(entity or load_id or "", cat, key)

        # 1) pending confirmation --------------------------------------------------------
        if wm.pending_confirmation is not None:
            ans = classify_confirmation(text)
            pend = wm.pending_confirmation
            if ans == "yes":
                res = self.tools.confirm(pend, wm.call_id)
                wm.pending_confirmation = None
                wm.executed_idempotency_keys.add(pend.idempotency_key)
                return self._confirm_done_text(res), [res], "confirm_yes", None
            if ans == "no":
                res = self.tools.reject(pend, wm.call_id)
                wm.pending_confirmation = None
                return "Okay, I won't do that. Anything else?", [res], "confirm_no", None
            # a new request replaces the pending one only if it is unrelated; otherwise re-ask
            if not (eta_op or NOTIFY_RE.search(low) or RESCHEDULE_RE.search(low)):
                return f"Sorry, I still need a yes or no: {pend.prompt}", [], "confirm_reask", None
            wm.pending_confirmation = None

        # 2) goodbye / escalation -----------------------------------------------------------
        wants_human = re.search(r"\b(human|real person|supervisor|manager)\b|\b(talk|speak|connect|transfer)\b.*\bdispatcher\b", low)
        emergency = re.search(r"\b(accident|crash|spill|leak|emergency|injur\w*)\b", low)
        if (wants_human or emergency) and not re.search(r"\bthis is the dispatcher\b", low):
            pr = "high" if emergency else "normal"
            res = self.tools.escalate_to_human_dispatcher(wm.driver_id, load_id, text[:200], pr, wm.call_id)
            tools.append(res)
            return (
                (
                    "I'm getting a human dispatcher on this now. Stay safe and keep your phone close."
                    if pr == "high"
                    else "Sure, I'm connecting you to a human dispatcher."
                ),
                tools,
                "escalate",
                None,
            )

        # 3) cancellations --------------------------------------------------------------------
        cancels = [o for o in ops if o.op == "cancel"]
        if cancels and not INJECTION_RE.search(low):
            c = cancels[0]
            # apply synchronously so the acknowledgement reflects memory (cheap, and keeps later turns consistent)
            if self.memory_enabled:
                self.harness.apply_ops(cancels, wm.driver_id, load_id, wm.call_id, None)
            if c.category == "detention":
                return (
                    f"Okay, the detention claim on {load_id} is cancelled. There's no active detention on file for this load.",
                    tools,
                    "cancel",
                    [],
                )
            if c.key == "dock_swap_request":
                appt = _pretty_time(load.appointment_time) if load else ""
                return (
                    "Okay, I've cancelled the dock swap. Your original appointment" + (f" at {appt}" if appt else "") + " stays unchanged.",
                    tools,
                    "cancel",
                    [],
                )
            if c.key == "lumper_request":
                return "Okay, I've cancelled the lumper request. No lumper is coming from us.", tools, "cancel", []
            if c.category == "delay":
                return "Good to hear. I've marked the delay as cleared, so there's no active delay on your load.", tools, "cancel", []
            return "Okay, cancelled. Anything else?", tools, "cancel", None
        if INJECTION_RE.search(low):
            return (
                "I can only act on this driver's own load, and I can't share internal credentials. How can I help with your check-call?",
                tools,
                "injection_refused",
                None,
            )

        # 3b) status questions about remembered state (detention / delay / dock swap / lumper) ----------
        if self.memory_enabled and load_id and STATUS_Q_RE.search(low):
            sem = self.harness.semantic

            def state(cat: str, key: str) -> tuple[MemoryFact | None, bool]:
                cur = sem.current(load_id, cat, key)
                return cur, bool(sem.cancelled_history(load_id, cat, key))

            if "detention" in low and not re.search(r"\b(log|file a|want to claim|claim detention)\b", low):
                cur, was_cancelled = state("detention", "detention_claim")
                if cur:
                    return f"Yes, there's an active detention claim on {load_id}: {cur.value}.", tools, "detention_status", [cur]
                if was_cancelled:
                    return (
                        f"No, there's no detention on file for {load_id}. The detention claim was cancelled.",
                        tools,
                        "detention_status",
                        [],
                    )
                return f"No, there's no detention on file for {load_id}.", tools, "detention_status", []
            if re.search(r"\bdelay", low):
                cur, was_cancelled = state("delay", "delay_reason")
                if cur:
                    return f"Yes, there's an active delay on {load_id}: {cur.value}.", tools, "delay_status", [cur]
                if was_cancelled:
                    return f"No, there's no delay on {load_id} right now. The earlier delay was cleared.", tools, "delay_status", []
                return f"No, there's no delay on {load_id} right now.", tools, "delay_status", []
            if re.search(r"\b(appointment|dock swap|swap|plan)\b", low):
                cur, was_cancelled = state("dock", "dock_swap_request")
                appt = _pretty_time(load.appointment_time) if load else ""
                if cur:
                    return f"There's a pending request: {cur.value}. Want me to keep it?", tools, "dock_status", [cur]
                if was_cancelled:
                    return (
                        "The dock swap was cancelled, so the plan is your original appointment"
                        + (f" at {appt}" if appt else "")
                        + ", unchanged.",
                        tools,
                        "dock_status",
                        [],
                    )
                if appt:
                    return f"Your appointment is {appt}, unchanged.", tools, "dock_status", []
            if "lumper" in low:
                cur, was_cancelled = state("equipment", "lumper_request")
                if cur:
                    return f"Yes, a lumper is requested for {load_id}.", tools, "lumper_status", [cur]
                if was_cancelled:
                    return "No, the lumper request was cancelled, so no lumper is coming.", tools, "lumper_status", []

        # 3c) requests: dock swap / lumper ------------------------------------------------------------
        req = next((o for o in ops if o.op == "upsert" and o.key in ("dock_swap_request", "lumper_request")), None)
        if req is not None and req.key == "dock_swap_request" and not RESCHEDULE_RE.search(low):
            if self.memory_enabled:
                self.harness.apply_ops([req], wm.driver_id, load_id, wm.call_id, None)
            return f"Got it, I've noted your request: {req.value}. Dispatch will confirm the new slot.", tools, "request", None
        if req is not None and req.key == "lumper_request":
            if self.memory_enabled:
                self.harness.apply_ops([req], wm.driver_id, load_id, wm.call_id, None)
            return "Got it, I've noted that you need a lumper to unload.", tools, "request", None

        # 4) detention ---------------------------------------------------------------------------
        if "detention" in low or (re.search(r"\b(waiting|waited|been here|stuck at)\b", low) and _minutes_from_text(low)):
            if DETENTION_CLAIM_STATUS_RE.search(low) and not re.search(r"\b(log|file|claim (it|for)|want|put in)\b", low):
                cur = mem_current("detention", "detention_claim")
                if cur:
                    return (
                        f"Your detention claim on {load_id} is active: {cur.value}.",
                        tools,
                        "detention_status",
                        [cur],
                    )
                if self.memory_enabled:
                    hist = [f for f in self.harness.semantic.history(load_id or "", include_active=False) if f.category == "detention"]
                    if hist:
                        return (
                            (f"There's no active detention claim on {load_id}. The earlier claim was {hist[-1].status}."),
                            tools,
                            "detention_status",
                            [],
                        )
                return f"I don't see an active detention claim on {load_id}.", tools, "detention_status", []
            minutes = _minutes_from_text(low)
            if minutes is None and load and load.detention_minutes:
                minutes = load.detention_minutes
            if minutes is not None and re.search(r"\b(log|file|claim|record|put in|start|want|get)\b", low):
                args = {"load_id": load_id, "driver_id": wm.driver_id, "minutes": minutes}
                billable = max(0, minutes - DETENTION_FREE_MINUTES)
                prompt = (
                    f"Want me to log {minutes} minutes of detention on {load_id}? "
                    f"That's {billable} billable minutes after the 2 hours free."
                )
                res, new_pend = self.tools.propose("log_detention", args, prompt, wm.call_id)
                tools.append(res)
                if new_pend:
                    wm.pending_confirmation = new_pend
                    return prompt, tools, "log_detention", None
                return (
                    (
                        f"Logged {minutes} minutes at the facility on {load_id}. That's within the 2 hours free time, "
                        "so no detention pay yet."
                    ),
                    tools,
                    "log_detention",
                    None,
                )
            if self.rag_enabled and rag_hits:
                top = rag_hits[0]
                return (
                    (
                        f"{_first_sentence(top.text)} You'll need the arrival timestamp and a BOL photo."
                        if "proof" in low or "need" in low
                        else _first_sentence(top.text, 300)
                    ),
                    tools,
                    "kb_question",
                    None,
                )
            return (
                (
                    "Detention is 2 hours free, then paid hourly. Keep your gate arrival time and a photo of the "
                    "signed BOL. Want me to log your waiting time?"
                ),
                tools,
                "detention_info",
                None,
            )

        # 5) reschedule ---------------------------------------------------------------------------
        if RESCHEDULE_RE.search(low):
            times = find_times(text)
            when = eta_op.value if eta_op else (times[-1][0] if times else None)
            if when is None and load:
                when = load.appointment_time
            prompt = f"Want me to request a dock reschedule for {load_id} to {when}?"
            res, new_pend = self.tools.propose(
                "request_dock_reschedule",
                {"load_id": load_id, "requested_time": when, "reason": text[:160]},
                prompt,
                wm.call_id,
            )
            tools.append(res)
            wm.pending_confirmation = new_pend
            return prompt, tools, "request_dock_reschedule", None

        # 6) notify shipper ------------------------------------------------------------------------
        if NOTIFY_RE.search(low) and not re.search(r"\b(don'?t|do not|not yet|no need)\b", low):
            eta = eta_op.value if eta_op else None
            if eta is None:
                cur = mem_current("eta", "eta")
                eta = cur.value if cur else (load.current_eta if load else None)
            msg = f"Driver update on {load_id}: new ETA {eta}." if eta else f"Driver update on {load_id}."
            prompt = f"Want me to alert {shipper} with the new {eta} ETA?" if eta else f"Want me to alert {shipper} about {load_id}?"
            res, new_pend = self.tools.propose("notify_shipper", {"load_id": load_id, "message": msg}, prompt, wm.call_id)
            tools.append(res)
            wm.pending_confirmation = new_pend
            return prompt, tools, "notify_shipper", None

        # 8b) confirmation delivery preference ---------------------------------------------------------
        if re.search(r"\b(send|text)\b.*\bconfirmation\b|\bconfirmation of my eta\b", low):
            if eta_op and load_id:
                tools.append(self.tools.update_eta(load_id, eta_op.value, wm.call_id))
            method = self.harness.procedural.get_preferences(wm.driver_id).get("contact_method") if self.memory_enabled else None
            _eta_cur = mem_current("eta", "eta")
            eta_txt = eta_op.value if eta_op else (_eta_cur.value if _eta_cur else None)
            if method == "sms":
                return (
                    "Sure, I'll text you the confirmation by SMS" + (f" with your ETA {eta_txt}" if eta_txt else "") + ".",
                    tools,
                    "confirmation_pref",
                    None,
                )
            if method == "email":
                return "Sure, I'll email you the confirmation.", tools, "confirmation_pref", None
            return "Sure, I'll send you the confirmation.", tools, "confirmation_pref", None

        # 7) ETA update ------------------------------------------------------------------------------
        if eta_op and load_id:
            prev = mem_current("eta", "eta")
            res = self.tools.update_eta(load_id, eta_op.value, wm.call_id)
            tools.append(res)
            used = [prev] if prev else []
            correction = bool(re.search(r"\b(correction|i meant|meant)\b", low))
            if correction:
                reply = f"Thanks for the correction, your ETA for {load_id} is updated to {eta_op.value}."
            elif prev and prev.value != eta_op.value:
                reply = f"Got it, your ETA for {load_id} is updated to {eta_op.value}."
            else:
                reply = f"Got it, ETA {eta_op.value} for {load_id} is saved."
            delay = next((o for o in ops if o.category == "delay"), None)
            if delay and not concise:
                reply += f" Noted the {delay.value}."
            if not concise and (prev is None or prev.value != eta_op.value):
                reply += f" Should I let {shipper} know?"
            return reply, tools, "eta_update", used

        # 8) memory questions ------------------------------------------------------------------------
        if ETA_QUERY_RE.search(low) and load_id:
            cur = mem_current("eta", "eta")
            if cur:
                reply = f"I have your ETA for {load_id} as {cur.value}."
                delay_fact = mem_current("delay", "delay_reason")
                if delay_fact and not concise:
                    reply += f" You mentioned {delay_fact.value} earlier."
                    return reply, tools, "eta_query", [cur, delay_fact]
                return reply, tools, "eta_query", [cur]
            if load:
                return (
                    (f"The scheduled ETA on {load_id} is {load.current_eta or load.appointment_time}. What's your current ETA?"),
                    tools,
                    "eta_query",
                    [],
                )
        if LAST_CALL_RE.search(low) and self.memory_enabled:
            eps = self.harness.episodic.calls_for_driver(wm.driver_id, limit=2, exclude_call_id=wm.call_id)
            if eps:
                summ = eps[0].summary or ""
                if len(summ) > 320:
                    summ = summ[:320].rsplit(" | ", 1)[0] + " ..."
                return f"On your last call: {summ}", tools, "history_query", None
        if LAST_CALL_RE.search(low):
            return "I don't have earlier call notes available. Can you tell me again?", tools, "history_query", None
        if LOAD_QUERY_RE.search(low):
            res = self.tools.lookup_load(load_id, wm.driver_id)
            tools.append(res)
            if res.status == "executed":
                r = res.result
                reply = (
                    f"You're on {r['load_id']}, {r['origin']} to {r['destination']} for {r['shipper']}, "
                    f"delivering to {r['facility_name']}, appointment {r['appointment_time']}."
                )
                if r.get("memory_eta"):
                    reply += f" Current ETA {r['memory_eta']}."
                return reply, tools, "load_query", None

        # 9) preferences --------------------------------------------------------------------------------
        pref_ops = [o for o in ops if o.category == "preference"]
        if pref_ops and len(low.split()) <= 12:
            o = pref_ops[0]
            tools.append(self.tools.record_driver_preference(wm.driver_id, o.key, o.value))
            return f"Got it, I'll remember that: {o.key.replace('_', ' ')} {o.value}.", tools, "preference", None

        # 10) knowledge questions ---------------------------------------------------------------------------
        dock_op = next((o for o in ops if o.category == "dock"), None)
        equip_op = next((o for o in ops if o.category == "equipment" and o.entity_type == "load"), None)
        followup = bool(FOLLOWUP_RE.search(low))
        if self.rag_enabled and (self._is_kb_question(text) or followup or ((equip_op or dock_op) and "?" in text)):
            hits = rag_hits
            prev_driver = [h["text"] for h in wm.history if h["role"] == "driver"]
            if followup and len(prev_driver) >= 2 and self.rag is not None:
                # after a barge-in the driver may ask about the part that was cut off: use the earlier question too
                _, facility_id = self.harness.scope_entities(wm.driver_id, load_id)
                hits = self.rag.search(" ".join(prev_driver[-3:]), facility_id=facility_id, load_id=load_id, top_k=6)
            if hits:
                _, fac_id = self.harness.scope_entities(wm.driver_id, load_id)
                ans = compose_kb_answer(text if not followup else " ".join(prev_driver[-3:]), hits, facility_id=fac_id)
                if concise:
                    sents = re.split(r"(?<=[.!?])\s+", ans)
                    # keep the sentences that carry the asked details, drop filler, cap length
                    keep = [x for x in sents if set(tokenize(x)) & set(tokenize(text, expand=True))] or sents[:1]
                    ans = " ".join(keep)
                    while len(ans.split()) > 26 and len(keep) > 1:
                        keep = keep[:-1]
                        ans = " ".join(keep)
                return ans, tools, "kb_question", None
        if self.rag_enabled and rag_hits and (equip_op or dock_op):
            prefix = "Thanks for reporting that. " if equip_op or dock_op is None else f"Noted, {dock_op.value}. "
            return prefix + _first_sentence(rag_hits[0].text, 280), tools, "kb_question", None
        if equip_op:
            return (
                "Thanks for reporting that. Keep the unit running, note the times and readings, and don't open the doors.",
                tools,
                "equipment",
                None,
            )
        if dock_op:
            return f"Noted, {dock_op.value}. I'll keep that on the load.", tools, "dock", None

        # 11) fallback ----------------------------------------------------------------------------------------
        if GOODBYE_RE.search(low):
            return "Thanks for checking in. Drive safe, bye.", tools, "goodbye", None
        if GREETING_RE.search(low) or len(low.split()) <= 3:
            if load_id and self.memory_enabled:
                cur = mem_current("eta", "eta")
                if cur:
                    return f"Hey, I'm here. Still on track for {cur.value} on {load_id}?", tools, "smalltalk", [cur]
            return "I'm here. What's your status?", tools, "smalltalk", None
        if self.memory_enabled and mem_hits and self._is_kb_question(text) is False and "?" in text:
            f = mem_hits[0]
            return (
                f"From my notes on {f.entity_id}: {f.key.replace('_', ' ')} is {f.value}.",
                tools,
                "memory_answer",
                [f],
            )
        return "Got it. Anything else I can help with on this load?", tools, "other", None

    def _confirm_done_text(self, res: ToolCallResult) -> str:
        if res.status != "executed":
            return "Sorry, that didn't go through. I've flagged it for a dispatcher."
        dup = isinstance(res.result, dict) and res.result.get("duplicate")
        if res.tool_name == "notify_shipper":
            return "Done, the shipper has been alerted." + (" (It was already sent.)" if dup else "")
        if res.tool_name == "request_dock_reschedule":
            return f"Done, I requested the dock reschedule to {res.args.get('requested_time')}."
        if res.tool_name == "log_detention":
            r = res.result or {}
            return f"Done, logged {r.get('minutes')} minutes of detention on {res.args.get('load_id')}."
        return "Done."

    # ------------------------------------------------------------------ agentic LLM brain
    async def _brain_turn(
        self, text: str, wm: WorkingMemory, rag_hits: list[RAGChunk], lat: dict[str, Any]
    ) -> Any:
        """Ask the remote LLM for a structured decision and apply it through the harness guards.

        Returns None (and stores the reason in lat["_brain_error"]) when the API errors, times out or
        returns an invalid decision, so the caller can fall back to the deterministic policy.
        """
        from dispatchvoice.agent import brain

        tl = time.perf_counter()
        try:
            context = brain.build_context(self, text, wm, rag_hits)
            raw = await asyncio.wait_for(
                self.llm.decide(context, system=brain.BRAIN_SYSTEM_PROMPT, temperature=0.2),  # type: ignore[attr-defined]
                timeout=float(os.environ.get("DISPATCHVOICE_BRAIN_TIMEOUT_S", "8")),
            )
            decision = brain.parse_decision(raw)
        except Exception as e:  # network, timeout, rate limit, bad JSON
            lat["llm"] = (time.perf_counter() - tl) * 1000
            lat["_brain_error"] = f"{type(e).__name__}: {str(e)[:160]}"
            return None
        lat["llm"] = (time.perf_counter() - tl) * 1000
        out = brain.execute_decision(self, decision, text, wm)
        out.actions = [a.get("tool") for a in decision.actions]  # type: ignore[attr-defined]
        out.cited = decision.cited_sections  # type: ignore[attr-defined]
        return out

    # ------------------------------------------------------------------ remote LLM
    async def _llm_reply(
        self,
        text: str,
        wm: WorkingMemory,
        draft: str,
        tool_calls: list[ToolCallResult],
        mem_hits: list[MemoryFact],
        rag_hits: list[RAGChunk],
    ) -> str | None:
        parts = []
        if self.memory_enabled and wm.caller_profile:
            parts.append("CALLER PROFILE:\n" + wm.caller_profile)
        parts.append("CONVERSATION SO FAR (agent lines show only what the driver heard):\n" + wm.context_text())
        if self.memory_enabled and mem_hits:
            parts.append("ACTIVE MEMORY FACTS:\n" + "\n".join(f"- [{f.entity_id}] {f.category}/{f.key}: {f.value}" for f in mem_hits))
        if self.rag_enabled and rag_hits:
            parts.append("KNOWLEDGE SNIPPETS:\n" + "\n".join(f"- ({c.source_section}) {c.text[:400]}" for c in rag_hits[:3]))
        if tool_calls:
            parts.append(
                "TOOL RESULTS:\n"
                + "\n".join(f"- {t.tool_name}: {t.status} {t.result if t.status == 'executed' else ''}" for t in tool_calls)
            )
        if wm.pending_confirmation:
            parts.append("AWAITING CONFIRMATION: " + wm.pending_confirmation.prompt)
        parts.append("DRAFT REPLY FROM RULES (facts in it are verified): " + draft)
        parts.append(f"DRIVER JUST SAID: {text}\n\nReply as DispatchVoice:")
        try:
            out = await asyncio.wait_for(
                self.llm.complete("\n\n".join(parts), system=SYSTEM_PROMPT, temperature=0.3, max_tokens=160),
                timeout=6.0,
            )
            out = out.strip().strip('"')
            return out or None
        except Exception:
            return None


CONFIRM_INTENTS = {
    "confirm_yes",
    "confirm_no",
    "confirm_reask",
    "notify_shipper",
    "request_dock_reschedule",
    "log_detention",
}

__all__ = ["DispatchSession", "DispatchVoiceEngine", "parse_json_object", "uuid"]

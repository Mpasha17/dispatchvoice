"""Session contract between the voice layer and the agent core, plus a stub.

:class:`SessionProtocol` mirrors the core engine's ``DispatchSession`` so the
voice pipeline and web server can run against either. :class:`StubDispatchSession`
is a self-contained stand-in with seeded freight data, a tiny keyword memory
with supersession, and keyword RAG over facility guides, so the server and UI
work before the core is merged in.
"""

from __future__ import annotations

import asyncio
import inspect
import re
import time
from datetime import datetime, timedelta, timezone
from typing import Any, Protocol, runtime_checkable

IST = timezone(timedelta(hours=5, minutes=30))


@runtime_checkable
class SessionProtocol(Protocol):
    """What the voice layer needs from an agent session (one per call/driver)."""

    async def start_call(self, driver_id: str) -> Any: ...

    async def on_partial_transcript(self, text: str) -> Any:
        """Speculative hook: prefetch memory/RAG while the driver is still talking."""
        ...

    async def handle_utterance(self, text: str) -> Any:
        """Final driver turn -> agent reply (str or dict with at least ``reply``)."""
        ...

    async def on_barge_in(self, event: Any) -> Any:
        """Driver interrupted; ``event`` has ``heard_prefix`` and ``cut_off_suffix``."""
        ...

    async def end_call(self) -> Any: ...

    def get_inspector_state(self) -> dict: ...


async def maybe_await(value: Any) -> Any:
    if inspect.isawaitable(value):
        return await value
    return value


async def call_session(session: Any, name: str, *args: Any, default: Any = None) -> Any:
    """Call an optional session method, awaiting if needed. Missing methods return default."""
    fn = getattr(session, name, None)
    if fn is None:
        return default
    return await maybe_await(fn(*args))


def normalize_reply(result: Any) -> dict:
    """Normalise whatever ``handle_utterance`` returns into a dict with ``reply``.

    Accepts a plain string, a dict, a pydantic model or any object with a
    ``reply`` / ``text`` / ``response`` attribute.
    """
    if result is None:
        return {"reply": ""}
    if isinstance(result, str):
        return {"reply": result}
    if hasattr(result, "model_dump"):
        try:
            result = result.model_dump()
        except Exception:  # pragma: no cover
            pass
    if not isinstance(result, dict):
        d = {
            k: getattr(result, k)
            for k in dir(result)
            if not k.startswith("_") and not callable(getattr(result, k))
        }
        result = d
    out = dict(result)
    if "reply" not in out:
        for k in ("reply_text", "text", "response", "agent_reply", "answer", "message"):
            if isinstance(out.get(k), str):
                out["reply"] = out[k]
                break
    out.setdefault("reply", "")
    if "latency" not in out and isinstance(out.get("latency_breakdown_ms"), dict):
        out["latency"] = out["latency_breakdown_ms"]
    if not out.get("tool_confirmation"):
        tc = out.get("pending_confirmation") or out.get("tool_calls")
        if tc:
            out["tool_confirmation"] = tc
    return out


# --------------------------------------------------------------------------- stub data

STUB_DRIVERS = [
    {
        "driver_id": "D-101",
        "name": "Ravi Kumar",
        "phone": "+91 98xxx xx101",
        "carrier": "BlueLine Carriers",
        "truck": "KA-01-AB-4521",
    },
    {
        "driver_id": "D-102",
        "name": "Suresh Patel",
        "phone": "+91 98xxx xx102",
        "carrier": "RoadRunner Logistics",
        "truck": "MH-12-CD-7788",
    },
    {
        "driver_id": "D-103",
        "name": "Anita Das",
        "phone": "+91 98xxx xx103",
        "carrier": "NorthStar Freight",
        "truck": "DL-04-EF-1902",
    },
]

STUB_LOADS = [
    {
        "load_id": "L-5501",
        "driver_id": "D-101",
        "origin": "Bengaluru DC",
        "destination": "Joliet Cross-Dock",
        "facility": "Joliet Cross-Dock",
        "appointment": "16:00",
        "eta": "15:30",
        "status": "in_transit",
        "commodity": "auto parts",
    },
    {
        "load_id": "L-5502",
        "driver_id": "D-102",
        "origin": "Pune",
        "destination": "Bhiwandi Warehouse 3",
        "facility": "Bhiwandi Warehouse 3",
        "appointment": "18:30",
        "eta": "18:00",
        "status": "loading",
        "commodity": "FMCG",
    },
    {
        "load_id": "L-5503",
        "driver_id": "D-103",
        "origin": "Gurugram",
        "destination": "Jaipur Cold Store",
        "facility": "Jaipur Cold Store",
        "appointment": "11:00",
        "eta": "10:40",
        "status": "in_transit",
        "commodity": "frozen food (reefer)",
    },
]

STUB_KB = [
    {
        "doc_id": "joliet-guide",
        "title": "Joliet Cross-Dock Driver Guide",
        "section": "Check-in",
        "text": (
            "Drivers must check in at Gate 4 with the load number and seal number. "
            "Live unloads use doors 12 to 18."
        ),
    },
    {
        "doc_id": "joliet-guide",
        "title": "Joliet Cross-Dock Driver Guide",
        "section": "Detention",
        "text": (
            "Detention pay starts after 2 hours of waiting past the appointment time, at 25 dollars per hour."
        ),
    },
    {
        "doc_id": "detention-policy",
        "title": "Carrier Detention & Lumper Policy",
        "section": "Lumper fees",
        "text": (
            "Lumper fees must be approved by dispatch before payment. Keep the "
            "lumper receipt for reimbursement."
        ),
    },
    {
        "doc_id": "bhiwandi-guide",
        "title": "Bhiwandi Warehouse 3 SOP",
        "section": "Arrival",
        "text": (
            "Report to the north gate office. Night deliveries after 20:00 need "
            "prior approval from the warehouse supervisor."
        ),
    },
    {
        "doc_id": "reefer-sop",
        "title": "Reefer Handling SOP",
        "section": "Temperature",
        "text": (
            "Frozen loads must stay at or below minus 18 degrees Celsius. Report "
            "any reefer alarm to dispatch immediately."
        ),
    },
]

_STOP = {
    "the",
    "a",
    "an",
    "is",
    "at",
    "to",
    "of",
    "and",
    "i",
    "my",
    "you",
    "for",
    "on",
    "in",
    "it",
    "me",
    "do",
    "what",
    "can",
}


def _tokens(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in _STOP}


def _parse_time(text: str) -> str | None:
    t = text.lower()
    m = re.search(r"\b(\d{1,2})[:.](\d{2})\s*(am|pm|a\.m\.|p\.m\.)?", t)
    if m:
        h, mi = int(m.group(1)), int(m.group(2))
        ap = (m.group(3) or "").replace(".", "")
        if ap == "pm" and h < 12:
            h += 12
        if ap == "am" and h == 12:
            h = 0
        if 0 <= h < 24 and 0 <= mi < 60:
            return f"{h:02d}:{mi:02d}"
    words = {
        "one": 1,
        "two": 2,
        "three": 3,
        "four": 4,
        "five": 5,
        "six": 6,
        "seven": 7,
        "eight": 8,
        "nine": 9,
        "ten": 10,
        "eleven": 11,
        "twelve": 12,
    }
    m = re.search(
        r"\b(\d{1,2}|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve)\s*(?:o'?clock)?\s*(am|pm)\b",
        t,
    )
    if m:
        h = int(m.group(1)) if m.group(1).isdigit() else words[m.group(1)]
        if m.group(2) == "pm" and h < 12:
            h += 12
        return f"{h:02d}:00"
    m = re.search(
        r"\b(\d{1,2}|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve)"
        r"\s*(thirty|fifteen|forty five)\b",
        t,
    )
    if m:
        h = int(m.group(1)) if m.group(1).isdigit() else words[m.group(1)]
        mi = {"thirty": 30, "fifteen": 15, "forty five": 45}[m.group(2)]
        if h < 12 and h >= 1 and "morning" not in t:
            h += 12 if h < 8 else 0
        return f"{h:02d}:{mi:02d}"
    return None


class StubDispatchSession:
    """Standalone demo session used until the core DispatchSession is merged."""

    def __init__(
        self, driver_id: str = "D-101", memory_enabled: bool = True, rag_enabled: bool = True
    ) -> None:
        self.driver_id = driver_id
        self.memory_enabled = memory_enabled
        self.rag_enabled = rag_enabled
        self.driver = next((d for d in STUB_DRIVERS if d["driver_id"] == driver_id), STUB_DRIVERS[0])
        self.load = dict(
            next((ld for ld in STUB_LOADS if ld["driver_id"] == self.driver["driver_id"]), STUB_LOADS[0])
        )
        self.facts: list[dict] = []
        self.episodes: list[dict] = []
        self.preferences: list[dict] = []
        self.kb: list[dict] = [dict(x) for x in STUB_KB]
        self.rag_hits: list[dict] = []
        self.turns: list[dict] = []
        self.prefetched: list[str] = []
        self.barge_ins: list[dict] = []
        self.call_active = False
        self.call_started: str | None = None
        self._fact_seq = 0
        self._seed_history()

    # ------------------------------------------------------------------ memory helpers
    def _now(self) -> str:
        return datetime.now(IST).isoformat(timespec="seconds")

    def _seed_history(self) -> None:
        self.episodes.append(
            {
                "call_id": "C-prev-1",
                "when": "yesterday 09:10 IST",
                "summary": (
                    f"Driver confirmed pickup for {self.load['load_id']} "
                    f"and reported an ETA of {self.load['eta']}."
                ),
            }
        )
        self.preferences.append(
            {"key": "language", "value": "English (comfortable with Hindi)", "source": "prior calls"}
        )
        self._write_fact("eta", self.load["eta"], source="previous check call")

    def _active(self, key: str) -> dict | None:
        for f in reversed(self.facts):
            if f["key"] == key and f["status"] == "active":
                return f
        return None

    def _write_fact(self, key: str, value: str, source: str = "this call", status: str = "active") -> dict:
        self._fact_seq += 1
        prev = self._active(key)
        fact = {
            "id": f"F{self._fact_seq}",
            "key": key,
            "value": value,
            "status": status,
            "source": source,
            "recorded_at": self._now(),
            "supersedes": None,
            "superseded_by": None,
        }
        if status == "active" and prev is not None and prev["value"] != value:
            prev["status"] = "superseded"
            prev["superseded_by"] = fact["id"]
            fact["supersedes"] = prev["id"]
        elif status == "active" and prev is not None:
            return prev
        self.facts.append(fact)
        return fact

    def _cancel_fact(self, key: str, reason: str) -> dict | None:
        prev = self._active(key)
        if prev:
            prev["status"] = "cancelled"
            prev["cancel_reason"] = reason
        return prev

    # ------------------------------------------------------------------ RAG
    def _retrieve(self, query: str, k: int = 3) -> list[dict]:
        q = _tokens(query)
        if not q:
            return []
        scored = []
        for doc in self.kb:
            overlap = q & _tokens(doc["title"] + " " + doc["section"] + " " + doc["text"])
            if overlap:
                scored.append((len(overlap), doc, sorted(overlap)))
        scored.sort(key=lambda x: -x[0])
        hits = []
        for rank, (score, doc, matched) in enumerate(scored[:k], start=1):
            hits.append(
                {
                    "doc_id": doc["doc_id"],
                    "title": doc["title"],
                    "section": doc["section"],
                    "text": doc["text"],
                    "rrf_score": round(1.0 / (60 + rank) + 0.001 * score, 5),
                    "bm25_rank": rank,
                    "vector_rank": rank,
                    "matched_terms": matched,
                    "citation": f"[{doc['title']} > {doc['section']}]",
                }
            )
        return hits

    def add_kb_document(self, title: str, text: str, doc_id: str | None = None) -> int:
        doc_id = doc_id or re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-") or f"doc-{len(self.kb)}"
        parts = [p.strip() for p in re.split(r"\n\s*\n|(?<=\.)\s{2,}", text) if p.strip()]
        if not parts:
            parts = [text.strip()]
        for i, p in enumerate(parts, start=1):
            self.kb.append({"doc_id": doc_id, "title": title, "section": f"Part {i}", "text": p})
        return len(parts)

    # ------------------------------------------------------------------ SessionProtocol
    async def start_call(self, driver_id: str) -> dict:
        self.call_active = True
        self.call_started = self._now()
        first = self.driver["name"].split()[0]
        eta_fact = self._active("eta")
        if self.memory_enabled and eta_fact:
            reply = (
                f"Hi {first}, this is DispatchVoice checking on load "
                f"{self.load['load_id']} to {self.load['destination']}. "
                f"Last time you gave an ETA of {eta_fact['value']}. Are you still on track for that?"
            )
        else:
            reply = (
                f"Hi {first}, this is DispatchVoice checking on load "
                f"{self.load['load_id']} to {self.load['destination']}. "
                f"What is your current ETA?"
            )
        return {"reply": reply, "inspector": self.get_inspector_state()}

    async def on_partial_transcript(self, text: str) -> dict:
        self.prefetched.append(text)
        hits = self._retrieve(text) if self.rag_enabled else []
        return {"prefetched": True, "rag_hits": hits}

    async def handle_utterance(self, text: str) -> dict:
        t_mem = time.perf_counter()
        await asyncio.sleep(0.005)
        hits = self._retrieve(text) if self.rag_enabled else []
        self.rag_hits = hits
        memory_rag_ms = (time.perf_counter() - t_mem) * 1000.0

        t_llm = time.perf_counter()
        low = text.lower()
        first = self.driver["name"].split()[0]
        tool_confirmation = None
        reply: str

        eta_time = _parse_time(text)
        mentions_eta = any(
            w in low for w in ("eta", "reach", "arrive", "there by", "get there", "late", "delay")
        )
        if any(w in low for w in ("cancel", "broke down", "breakdown", "can't make", "cannot make")):
            if self.memory_enabled:
                self._cancel_fact("eta", "driver reported cancellation/breakdown")
                self._write_fact("issue", text.strip(), source="this call")
            reply = (
                "Sorry to hear that. I've flagged the load for dispatch and cancelled the earlier ETA. "
                "Are you in a safe place, and do you need roadside assistance?"
            )
            tool_confirmation = {
                "tool": "flag_load",
                "status": "ok",
                "detail": f"{self.load['load_id']} flagged for dispatch review",
            }
        elif eta_time and (mentions_eta or True):
            if self.memory_enabled:
                f = self._write_fact("eta", eta_time)
                prev = next((x for x in self.facts if x["id"] == f.get("supersedes")), None)
                if prev:
                    reply = (
                        f"Got it, I've updated your ETA from {prev['value']} to {eta_time}. "
                        f"Your appointment at {self.load['facility']} is {self.load['appointment']}. "
                    )
                else:
                    reply = f"Thanks, I've noted your ETA as {eta_time}. "
            else:
                reply = f"Okay, you said {eta_time}. "
            if eta_time > self.load["appointment"]:
                reply += "That is after your appointment, so I'll let the receiver know. "
            reply += "Anything else I should pass on to dispatch?"
            tool_confirmation = {
                "tool": "update_eta",
                "status": "ok",
                "detail": f"{self.load['load_id']} ETA -> {eta_time}",
            }
        elif any(w in low for w in ("gate", "dock", "check in", "check-in", "where do i", "door")):
            if hits:
                top = hits[0]
                reply = f"{top['text']} {top['citation']}"
            else:
                reply = (
                    "I don't have the facility guide in front of me right now. "
                    "Please call the dock office on arrival."
                )
        elif any(w in low for w in ("detention", "waiting", "waited", "lumper")):
            if hits:
                reply = " ".join(f"{h['text']} {h['citation']}" for h in hits[:2])
            else:
                reply = "I'll have dispatch check the detention and lumper policy and get back to you."
        elif any(w in low for w in ("yes", "yeah", "on track", "still good", "correct")):
            eta_fact = self._active("eta")
            if self.memory_enabled and eta_fact:
                reply = (
                    f"Great, so you're still on for {eta_fact['value']} at {self.load['facility']}. "
                    f"Drive safe, {first}."
                )
            else:
                reply = "Thanks. Could you tell me your ETA again so I can confirm it?"
        elif any(w in low for w in ("bye", "that's all", "nothing else", "all good")):
            reply = f"Thanks for the check-in, {first}. Drive safe."
        else:
            reply = (
                "Thanks for the update. Can you confirm your current ETA and whether there are any delays?"
            )

        await asyncio.sleep(0.01)
        llm_ms = (time.perf_counter() - t_llm) * 1000.0
        self.turns.append({"driver": text, "agent": reply, "at": self._now()})
        return {
            "reply": reply,
            "memory_update": self.get_inspector_state().get("memory"),
            "rag_hits": hits,
            "tool_confirmation": tool_confirmation,
            "latency": {"memory_rag_ms": round(memory_rag_ms, 2), "llm_ms": round(llm_ms, 2)},
            "inspector": self.get_inspector_state(),
        }

    async def on_barge_in(self, event: Any) -> dict:
        d = (
            event.to_dict()
            if hasattr(event, "to_dict")
            else (event if isinstance(event, dict) else {"event": str(event)})
        )
        self.barge_ins.append(d)
        if self.turns:
            self.turns[-1]["agent_heard"] = d.get("heard_prefix", "")
            self.turns[-1]["agent_cut_off"] = d.get("cut_off_suffix", "")
        return {"recorded": True}

    async def end_call(self) -> dict:
        self.call_active = False
        summary = {
            "driver": self.driver["name"],
            "load_id": self.load["load_id"],
            "turns": len(self.turns),
            "barge_ins": len(self.barge_ins),
            "active_facts": [f for f in self.facts if f["status"] == "active"],
            "summary": "; ".join(f"{t['driver']} -> {t['agent'][:60]}" for t in self.turns[-3:])
            or "No driver turns.",
        }
        if self.turns:
            self.episodes.append(
                {"call_id": f"C-{len(self.episodes) + 1}", "when": self._now(), "summary": summary["summary"]}
            )
        return summary

    def set_memory_enabled(self, enabled: bool) -> None:
        self.memory_enabled = bool(enabled)

    def set_rag_enabled(self, enabled: bool) -> None:
        self.rag_enabled = bool(enabled)

    def get_inspector_state(self) -> dict:
        active = [f for f in self.facts if f["status"] == "active"]
        history = [f for f in self.facts if f["status"] != "active"]
        return {
            "driver": self.driver,
            "load": self.load,
            "memory_enabled": self.memory_enabled,
            "rag_enabled": self.rag_enabled,
            "memory": {
                "active": active,
                "superseded": history,
                "facts": self.facts,
            },
            "rag_hits": self.rag_hits if self.rag_enabled else [],
            "kb_size": len(self.kb),
            "episodes": list(reversed(self.episodes)),
            "preferences": self.preferences,
            "barge_ins": self.barge_ins,
            "turns": self.turns,
            "call_active": self.call_active,
            "engine": "stub",
        }


class StubDirectory:
    """Driver/load listing + KB ingest for the stub engine."""

    def __init__(self) -> None:
        self.sessions: dict[str, StubDispatchSession] = {}
        self.extra_kb: list[dict] = []

    def session(self, driver_id: str) -> StubDispatchSession:
        if driver_id not in self.sessions:
            s = StubDispatchSession(driver_id)
            for d in self.extra_kb:
                if d not in s.kb:
                    s.kb.append(dict(d))
            self.sessions[driver_id] = s
        return self.sessions[driver_id]

    def drivers(self) -> list[dict]:
        return [dict(d) for d in STUB_DRIVERS]

    def loads(self) -> list[dict]:
        return [dict(ld) for ld in STUB_LOADS]

    def ingest(self, title: str, text: str) -> int:
        n = 0
        doc_id = re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-")
        for s in list(self.sessions.values()) or [self.session("D-101")]:
            n = s.add_kb_document(title, text, doc_id)
        ref = next(iter(self.sessions.values()))
        self.extra_kb.extend(d for d in ref.kb if d["doc_id"] == doc_id and d not in self.extra_kb)
        return n

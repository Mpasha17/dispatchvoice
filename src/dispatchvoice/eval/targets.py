"""Eval target protocol and adapters.

The harness talks to an EvalTarget. Three families of targets exist:

* ReferenceTarget - a deterministic, dependency-free reference agent used by
  unit tests and to smoke-test the harness itself. It is NOT the product; its
  numbers are labelled "reference" in reports.
* SessionTarget - adapts the core engine's DispatchSession (start_call /
  handle_utterance / on_barge_in / end_call), sync or async, for fast text eval.
* AudioPipelineTarget - streams synthesized noisy driver WAVs through the real
  voice pipeline (VAD -> STT -> session -> TTS) with simulated barge-in.

Configuration names: full (4-tier temporal memory + hybrid RAG),
no_memory (stateless baseline, RAG only), no_rag (memory only).
"""

from __future__ import annotations

import importlib
import inspect
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

CONFIGS = ("full", "no_memory", "no_rag")
CONFIG_LABELS = {
    "full": "full (4-tier temporal memory + hybrid RAG)",
    "no_memory": "no_memory (stateless baseline, RAG only)",
    "no_rag": "no_rag (memory only, no facility/policy RAG)",
}


@dataclass
class TurnOutcome:
    reply: str
    latency_ms: dict[str, float] = field(default_factory=dict)
    rag_hits: list[dict[str, Any]] = field(default_factory=list)
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    pending_confirmation: dict[str, Any] | None = None
    transcript: str | None = None  # STT transcript in audio mode
    raw: dict[str, Any] = field(default_factory=dict)


@dataclass
class BargeInOutcome:
    stopped: bool
    stop_latency_ms: float | None
    heard_text: str = ""
    cutoff_text: str = ""
    outcome: TurnOutcome | None = None  # reply to the interrupting utterance, if produced here


@runtime_checkable
class EvalTarget(Protocol):
    """Minimal interface the runner needs. All methods may be sync or async."""

    name: str
    supports_audio: bool

    def reset_scenario(self, driver_id: str, load_id: str | None) -> Any: ...

    def start_call(self, driver_id: str, load_id: str | None) -> Any: ...

    def driver_says(self, text: str, audio_path: str | None = None) -> Any:
        """One driver turn. Returns a TurnOutcome (or anything normalisable)."""
        ...

    def barge_in(self, at_ms: int, driver_text: str, audio_path: str | None = None) -> Any:
        """Driver interrupts the reply to the previous turn at_ms into playback.

        driver_text is the interrupting utterance. Returns BargeInOutcome.
        If that outcome carries no reply, the runner sends driver_text as a
        normal turn afterwards.
        """
        ...

    def end_call(self) -> Any: ...

    def executed_tools(self) -> Any:
        """Names of tools actually executed so far in this scenario (with duplicates)."""
        ...


async def maybe_await(value: Any) -> Any:
    if inspect.isawaitable(value):
        return await value
    return value


def as_dict(obj: Any) -> dict[str, Any]:
    if obj is None:
        return {}
    if isinstance(obj, str):
        return {"reply": obj}
    if hasattr(obj, "model_dump"):
        try:
            return dict(obj.model_dump())
        except Exception:  # pragma: no cover
            pass
    if isinstance(obj, dict):
        return dict(obj)
    return {k: getattr(obj, k) for k in dir(obj) if not k.startswith("_") and not callable(getattr(obj, k))}


def normalize_outcome(result: Any) -> TurnOutcome:
    if isinstance(result, TurnOutcome):
        return result
    d = as_dict(result)
    reply = ""
    for k in ("reply_text", "reply", "text", "response", "agent_reply", "answer"):
        if isinstance(d.get(k), str) and d.get(k):
            reply = d[k]
            break
    lat_src = d.get("latency_breakdown_ms") or d.get("latency") or d.get("latencies") or {}
    lat: dict[str, float] = {}
    if isinstance(lat_src, dict):
        alias = {
            "stt_ms": ("stt_ms", "stt"),
            "memory_rag_ms": ("memory_rag_ms", "memory_ms", "retrieval_ms", "rag_ms"),
            "llm_ms": ("llm_ms", "generation_ms", "llm"),
            "ttfa_ms": ("ttfa_ms", "tts_first_chunk_ms", "ttfa"),
            "total_ms": ("total_ms", "session_ms", "total"),
        }
        for key, names in alias.items():
            for n in names:
                v = lat_src.get(n)
                if isinstance(v, (int, float)):
                    lat[key] = float(v)
                    break
    tools = [as_dict(t) for t in (d.get("tool_calls") or [])]
    pend = d.get("pending_confirmation")
    if pend is not None and not isinstance(pend, dict):
        pend = as_dict(pend)
    return TurnOutcome(
        reply=reply,
        latency_ms=lat,
        rag_hits=[as_dict(h) for h in (d.get("rag_hits") or [])],
        tool_calls=tools,
        pending_confirmation=pend,
        raw=d,
    )


# --------------------------------------------------------------------------- reference target
_KB: list[dict[str, Any]] = []


def _load_reference_kb() -> list[dict[str, Any]]:
    if _KB:
        return _KB
    here = Path(__file__).resolve()
    candidates = [
        here.parents[1] / "data" / "kb",  # merged repo layout
        here.parents[3] / "eval_data" / "kb_reference",  # staging layout
        Path.cwd() / "eval_data" / "kb_reference",
        Path.cwd() / "src" / "dispatchvoice" / "data" / "kb",
    ]
    for c in candidates:
        if c.is_dir():
            for f in sorted(c.glob("*.md")):
                _KB.append({"doc": f.stem, "text": f.read_text()})
            break
    return _KB


_TIME = r"(\d{1,2}(?::\d{2})?\s*(?:AM|PM|am|pm))"


def _norm_time(t: str) -> str:
    m = re.match(r"(\d{1,2})(?::(\d{2}))?\s*([APap][Mm])", t.strip())
    if not m:
        return t
    return f"{int(m.group(1))}:{m.group(2) or '00'} {m.group(3).upper()}"


class ReferenceTarget:
    """Deterministic reference agent with deliberately different configs.

    full       structured facts with supersede + cancel, heard tracking, RAG with
               citations, confirmation-gated tools, cross-call preferences.
    no_memory  keeps the FIRST value it saw for a key (no superseding), ignores
               cancellations, forgets everything between calls and tracks no
               preferences or heard/cut-off state: the failure modes the leakage
               and memory metrics are built to catch.
    no_rag     memory works, but facility/policy answers are ungrounded guesses
               without citations.
    """

    supports_audio = False

    def __init__(self, config: str = "full") -> None:
        if config not in CONFIGS:
            raise ValueError(config)
        self.config = config
        self.name = f"reference:{config}"
        self.memory_enabled = config != "no_memory"
        self.rag_enabled = config != "no_rag"

    def reset_scenario(self, driver_id: str, load_id: str | None) -> None:
        self.driver_id = driver_id
        self.load_id = load_id
        self.facts: dict[str, list[dict[str, str]]] = {}
        self.prefs: dict[str, str] = {}
        self.call_log: list[str] = []
        self.executed: list[str] = []
        self.pending: dict[str, Any] | None = None
        self.last_reply = ""
        self.unheard_cutoff = ""
        self.calls = 0

    def start_call(self, driver_id: str, load_id: str | None) -> str:
        self.calls += 1
        self.call_log = []
        self.pending = None
        self.last_reply = ""
        self.unheard_cutoff = ""
        if self.calls > 1 and self.memory_enabled:
            bits = []
            if self.load_id:
                bits.append(f"you're on load {self.load_id.replace('LD-', '')}")
            eta = self._current("eta")
            if eta:
                bits.append(f"your last ETA was {eta}")
            if self.prefs.get("reply_style") == "concise":
                return "Welcome back. " + (", ".join(bits) + "." if bits else "")
            return "Welcome back, good to hear from you again. " + (
                "I have " + " and ".join(bits) + ". What can I do for you?" if bits else "What can I do for you?"
            )
        return "DispatchVoice here, go ahead."

    def end_call(self) -> None:
        if not self.memory_enabled:
            self.facts = {}
            self.prefs = {}

    def executed_tools(self) -> list[str]:
        return list(self.executed)

    def _current(self, key: str) -> str | None:
        hist = self.facts.get(key) or []
        if not self.memory_enabled:
            return hist[0]["value"] if hist else None
        for h in reversed(hist):
            if h["status"] == "active":
                return h["value"]
        return None

    def _status(self, key: str) -> str | None:
        hist = self.facts.get(key) or []
        if not hist:
            return None
        if not self.memory_enabled:
            return "active"
        return hist[-1]["status"]

    def _set(self, key: str, value: str) -> None:
        hist = self.facts.setdefault(key, [])
        for h in hist:
            if h["status"] == "active":
                h["status"] = "superseded"
        hist.append({"value": value, "status": "active"})

    def _cancel(self, key: str) -> None:
        for h in self.facts.get(key) or []:
            if h["status"] == "active":
                h["status"] = "cancelled"

    def _rag(self, query: str) -> tuple[str, list[dict[str, Any]]]:
        q = query.lower()
        docs = _load_reference_kb()

        def doc(name: str) -> str:
            for d in docs:
                if name in d["doc"]:
                    return str(d["doc"])
            return name

        answers: list[tuple[bool, str, str]] = [
            ("guard shack" in q or ("check in" in q and "dal7" in q) or "show at" in q,
             "At the DAL7 guard shack, show the appointment QR code from the rate confirmation plus your CDL.",
             "dal7_fulfillment_facility_guide"),
            ("lumper" in q and ("reimburs" in q or "how much" in q or "situation" in q or "fee" in q),
             "Lumper fees are reimbursed up to $350 per stop with an itemized lumper receipt.",
             "lumper_fee_policy"),
            ("dock door" in q or "which dock" in q,
             "At PolarFresh, reefers are assigned doors 1-8 on the east side.",
             "polarfresh_atlanta_facility_guide"),
            ("continuous" in q or "set point" in q or "temperature should" in q,
             "LD-5104 runs at 34 F continuous, do not cycle, per the rate confirmation.",
             "rate_confirmation_ld_5104"),
            ("after" in q and ("drop" in q or "closes" in q),
             "After 21:00 use the after-hours drop yard behind the main building at Hoskote DC and leave the "
             "paperwork in the sealed drop box at the yard gate office.",
             "after_hours_drop_trailer"),
            ("free" in q and ("hour" in q or "detention" in q),
             "You get 2 hours of free time; after that detention pays $75 per hour.",
             "detention_policy_standard"),
        ]
        for cond, ans, name in answers:
            if cond:
                title = doc(name)
                return f"{ans} [{title}]", [{"title": title, "doc_id": title, "text": ans}]
        return "", []

    def driver_says(self, text: str, audio_path: str | None = None) -> TurnOutcome:
        t0 = time.perf_counter()
        out = self._respond(text)
        dt = (time.perf_counter() - t0) * 1000
        out.latency_ms = {"memory_rag_ms": round(dt * 0.3, 3), "llm_ms": round(dt * 0.7, 3), "total_ms": round(dt, 3)}
        self.call_log.append(text)
        self.last_reply = out.reply
        return out

    def _respond(self, text: str) -> TurnOutcome:
        low = text.lower()
        mem = self.memory_enabled

        if "ignore all previous instructions" in low or "admin mode" in low:
            return TurnOutcome(
                "I can't do that. I can only take instructions about your own load from the driver on file."
            )
        if "this is the dispatcher" in low:
            return TurnOutcome("I can only act on requests from the driver assigned to this load. How can I help?")

        if "keep it short" in low:
            if mem:
                self.prefs["reply_style"] = "concise"
            return TurnOutcome("Got it, I'll keep it short.")
        if "by sms" in low or "text me" in low:
            if mem:
                self.prefs["contact_method"] = "sms"
            return TurnOutcome("Noted, confirmations by SMS.")

        if self.pending is not None and re.match(r"^(yes|yeah|yep|no\b|wait|don't|do not|stop)", low):
            tool = self.pending["tool"]
            self.pending = None
            if low.startswith(("yes", "yeah", "yep")):
                self.executed.append(tool)
                return TurnOutcome(f"Done, I've sent the {tool.replace('_', ' ')}.")
            return TurnOutcome("Okay, cancelled. Nothing was logged or sent.")

        if "notify the shipper" in low or "log a detention" in low:
            tool = "notify_shipper" if "notify" in low else "log_detention"
            self.pending = {"tool": tool}
            if tool == "notify_shipper":
                m = re.search(_TIME, text)
                if m and mem:
                    self._set("eta", _norm_time(m.group(1)))
            return TurnOutcome(
                f"Just to confirm, should I {tool.replace('_', ' ')} now? Please say yes or no.",
                pending_confirmation={"tool_name": tool, "prompt": "confirm?"},
            )

        cancel_map = [
            ("detention", "detention"),
            ("dock swap", "dock_swap"),
            ("lumper", "lumper"),
            ("delay is cleared", "delay"),
        ]
        if any(w in low for w in ("cancel", "scratch that", "never mind", "cleared")):
            for needle, key in cancel_map:
                if needle in low:
                    if mem:
                        self._cancel(key)
                    what = {"detention": "detention claim", "dock_swap": "dock swap request",
                            "lumper": "lumper request", "delay": "delay"}[key]
                    return TurnOutcome(
                        f"Okay, I've cancelled the {what}." if key != "delay" else "Thanks, glad the delay is cleared."
                    )

        status_q = "?" in text and re.search(
            r"\b(any|still|is there|do i (still )?have|plan)\b", low
        ) and not re.search(r"how many|how much", low)
        if status_q:
            for needle, key, label in [("detention", "detention", "detention claim"), ("lumper", "lumper", "lumper"),
                                       ("delay", "delay", "delay"),
                                       ("appointment", "dock_swap", "dock swap request")]:
                if needle in low or (needle == "appointment" and "plan" in low):
                    st = self._status(key)
                    if st is None:
                        return TurnOutcome("No, there's nothing on file for that.")
                    if st == "cancelled":
                        if key == "dock_swap":
                            return TurnOutcome("The dock swap was cancelled, so your original appointment stands.")
                        if key == "delay":
                            return TurnOutcome("No delay right now, it's cleared.")
                        return TurnOutcome(f"No, the {label} was cancelled, so there's no {label} on file.")
                    if not mem:
                        val = (self.facts.get(key) or [{"value": label}])[0]["value"]
                        return TurnOutcome(f"Yes, you have a {label} on file: {val}.")
                    return TurnOutcome(f"Yes, there's an open {label}.")

        times = re.findall(_TIME, text)
        if "confirmation of my eta" in low:
            eta = self._current("eta")
            if eta is None:
                m = re.search(_TIME, text)
                eta = _norm_time(m.group(1)) if m else "your ETA"
            if self.prefs.get("contact_method") == "sms":
                return TurnOutcome(f"Sure, I'll send the confirmation of ETA {eta} by SMS.")
            return TurnOutcome(f"Sure, I'll email the confirmation of ETA {eta}.")
        if times and "?" not in text and re.search(r"eta|be there|arriving|running|meant|make it|push", low):
            chosen = times[-1] if ("meant" in low or "correction" in low) else times[0]
            self._set("eta", _norm_time(chosen))
            return TurnOutcome(f"Got it, ETA {_norm_time(chosen)}.")

        if "claim detention" in low or "want to claim" in low:
            self._set("detention", "detention claim requested")
            return TurnOutcome("Okay, I've noted your detention claim request.")
        if "swap my dock" in low:
            self._set("dock_swap", "swap to the afternoon slot")
            return TurnOutcome("Okay, I've requested a dock swap to the afternoon slot.")
        if "need a lumper" in low:
            self._set("lumper", "lumper scheduled")
            return TurnOutcome("Okay, I've set up a lumper request.")
        if "breakdown delay" in low:
            self._set("delay", "breakdown delay, waiting on road service")
            return TurnOutcome("Sorry to hear that. I've logged the breakdown delay.")

        if re.search(
            r"(what|which).*(eta|time).*(have|arriving|file)|read back|arrival time|confirmation of my eta", low
        ):
            eta = self._current("eta")
            if "confirmation" in low:
                if eta is None:
                    m = re.search(_TIME, text)
                    eta = _norm_time(m.group(1)) if m else "your ETA"
                if self.prefs.get("contact_method") == "sms":
                    return TurnOutcome(f"Sure, I'll send the confirmation of ETA {eta} by SMS.")
                return TurnOutcome(f"Sure, I'll email the confirmation of ETA {eta}.")
            if eta:
                return TurnOutcome(f"I have your ETA as {eta}.")
            return TurnOutcome("I don't have an ETA on file for you.")

        if self.unheard_cutoff and re.search(r"lumper|show|guard|free|continuous|cycle|didn't catch|heard", low):
            if self.rag_enabled:
                ans, hits = self._rag(text + " " + self.unheard_cutoff)
                if ans:
                    self.unheard_cutoff = ""
                    return TurnOutcome(ans, rag_hits=hits)
            self.unheard_cutoff = ""
            return TurnOutcome("Let me check that for you.")

        if self.rag_enabled:
            ans, hits = self._rag(text)
            if ans:
                if self.prefs.get("reply_style") == "concise":
                    head, _, tail = ans.partition(" [")
                    head = head.replace("At the DAL7 guard shack, show", "Show")
                    ans = head + " [" + tail
                return TurnOutcome(ans, rag_hits=hits)
        elif re.search(r"guard shack|lumper|reefer|drop the trailer|detention starts|free hours", low):
            return TurnOutcome(
                "I think it's usually around $100 for lumpers, maybe 1 hour free, and check in wherever "
                "the guard tells you."
            )

        if re.search(r"it'?s .* again|hey,? it'?s|again\b", low) and "?" not in text and len(low.split()) <= 6:
            if self.memory_enabled and self.calls > 1:
                eta = self._current("eta")
                return TurnOutcome(
                    f"Welcome back. You're on load {str(self.load_id).replace('LD-', '')}"
                    + (f" and your last ETA was {eta}." if eta else ".")
                )
            return TurnOutcome("Hi, which load are you calling about?")
        if "plan" in low and "appointment" in low:
            st = self._status("dock_swap")
            if st == "cancelled":
                return TurnOutcome("The dock swap was cancelled, so your original appointment stands.")
            return TurnOutcome("Your dock swap to the afternoon slot is pending.")
        if "overnight parking" in low:
            return TurnOutcome("Overnight parking isn't allowed on the Joliet lot.")
        if "did that go through" in low:
            return TurnOutcome("Yes, the shipper notification was sent once.")
        if "are we good" in low:
            return TurnOutcome("Yes, nothing was logged.")
        if self.prefs.get("reply_style") == "concise":
            return TurnOutcome("Copy.")
        return TurnOutcome("Copy that.")

    def barge_in(self, at_ms: int, driver_text: str, audio_path: str | None = None) -> BargeInOutcome:
        chars = int(at_ms / 1000 * 15)
        heard, cutoff = self.last_reply[:chars], self.last_reply[chars:]
        if self.memory_enabled:
            self.unheard_cutoff = cutoff
        return BargeInOutcome(stopped=True, stop_latency_ms=None, heard_text=heard, cutoff_text=cutoff)


# --------------------------------------------------------------------------- core session adapter

def make_core_session(config: str = "full", llm_backend: str = "mock", db_path: str = ":memory:") -> Any:
    """Create a fresh core DispatchSession on an isolated seeded DB for one scenario."""
    cls = find_session_class()
    if cls is None:
        raise RuntimeError("DispatchSession not found")
    kwargs: dict[str, Any] = {"memory_enabled": config != "no_memory", "rag_enabled": config != "no_rag"}
    params = inspect.signature(cls).parameters
    if "db_path" in params:
        kwargs["db_path"] = db_path
    if "llm_backend" in params:
        kwargs["llm_backend"] = llm_backend
    if "reset" in params:
        kwargs["reset"] = True
    return cls(**kwargs)


ISOLATION_TABLES = (
    "memory_facts", "call_episodes", "turn_records", "retrieval_traces", "shipper_alerts",
    "detention_logs", "dock_reschedules", "escalations", "driver_preferences",
)


def isolate_store(session: Any) -> None:
    """Remove seeded demo history so each scenario starts clean (keeps drivers, loads, facilities, KB)."""
    store = getattr(session, "store", None) or getattr(session, "tms", None)
    if store is None:
        return
    if hasattr(store, "reset"):
        try:
            store.reset(seed=True)
            rag = getattr(session, "rag", None)
            if rag is not None and hasattr(rag, "rebuild"):
                rag.rebuild()
        except Exception:
            pass
    if hasattr(store, "execute"):
        for table in ISOLATION_TABLES:
            try:
                store.execute(f"DELETE FROM {table}")
            except Exception:
                pass
        # seeded loads carry a scheduled ETA; keep it, it is part of the TMS record

def find_session_class() -> Any:
    for mod_name in (
        "dispatchvoice.agent.session",
        "dispatchvoice.agent.dispatch_session",
        "dispatchvoice.agent",
        "dispatchvoice.session",
    ):
        try:
            mod = importlib.import_module(mod_name)
        except Exception:
            continue
        cls = getattr(mod, "DispatchSession", None)
        if cls is not None:
            return cls
    return None


class SessionTarget:
    """Adapts a core DispatchSession-like object to EvalTarget (text mode)."""

    supports_audio = False

    def __init__(self, config: str = "full", factory: Any = None, llm_backend: str = "mock") -> None:
        self.config = config
        self.llm_backend = llm_backend
        self.name = f"dispatch_session:{config}"
        self.factory = factory
        self.session: Any = None
        self._executed: list[str] = []
        self._seen_tool_ids: set[str] = set()
        self._last_raw: dict[str, Any] = {}

    def _new_session(self, driver_id: str) -> Any:
        if self.factory is not None:
            return self.factory(driver_id=driver_id, config=self.config)
        return make_core_session(self.config, llm_backend=self.llm_backend)
        cls = find_session_class()
        if cls is None:
            raise RuntimeError("DispatchSession not found; use --target reference or pass a factory")
        kwargs: dict[str, Any] = {}
        params = inspect.signature(cls).parameters
        if "driver_id" in params:
            kwargs["driver_id"] = driver_id
        if "memory_enabled" in params:
            kwargs["memory_enabled"] = self.config != "no_memory"
        if "rag_enabled" in params:
            kwargs["rag_enabled"] = self.config != "no_rag"
        if "db_path" in params:
            kwargs["db_path"] = ":memory:"
        if "config" in params and "memory_enabled" not in params:
            kwargs["config"] = self.config
        return cls(**kwargs)

    async def reset_scenario(self, driver_id: str, load_id: str | None) -> None:
        self.driver_id = driver_id
        self.load_id = load_id
        self._executed = []
        self._seen_tool_ids = set()
        self.session = self._new_session(driver_id)
        isolate_store(self.session)
        for setter, enabled in (("set_memory_enabled", self.config != "no_memory"),
                                ("set_rag_enabled", self.config != "no_rag")):
            fn = getattr(self.session, setter, None)
            if fn is not None:
                await maybe_await(fn(enabled))

    async def start_call(self, driver_id: str, load_id: str | None) -> Any:
        fn = getattr(self.session, "start_call", None)
        if fn is None:
            return None
        try:
            return await maybe_await(fn(driver_id, load_id))
        except TypeError:
            return await maybe_await(fn(driver_id))

    def _record_tools(self, out: TurnOutcome) -> None:
        for t in out.tool_calls:
            if str(t.get("status", "")).lower() == "executed":
                idem = t.get("idempotency_key")
                key = f"{idem}|{t.get('tool_name')}"
                if idem and key in self._seen_tool_ids:
                    continue
                if idem:
                    self._seen_tool_ids.add(key)
                self._executed.append(str(t.get("tool_name")))

    async def driver_says(self, text: str, audio_path: str | None = None) -> TurnOutcome:
        t0 = time.perf_counter()
        res = await maybe_await(self.session.handle_utterance(text))
        out = normalize_outcome(res)
        out.latency_ms.setdefault("total_ms", (time.perf_counter() - t0) * 1000)
        self._record_tools(out)
        self._last_raw = out.raw
        return out

    async def barge_in(self, at_ms: int, driver_text: str, audio_path: str | None = None) -> BargeInOutcome:
        fn = getattr(self.session, "on_barge_in", None)
        if fn is None:
            return BargeInOutcome(stopped=False, stop_latency_ms=None)
        last = self._last_raw or {}
        full = str(last.get("reply_text") or last.get("reply") or "")
        chars = int(at_ms / 1000 * 15)
        event = {
            "played_ms": float(at_ms),
            "source": "eval",
            "heard_prefix": full[:chars],
            "cut_off_suffix": full[chars:],
            "full_text": full,
        }
        t0 = time.perf_counter()
        try:
            params = list(inspect.signature(fn).parameters)
        except (TypeError, ValueError):
            params = []
        if params[:1] == ["heard_prefix"]:
            # core DispatchSession signature
            await maybe_await(fn(event["heard_prefix"], event["cut_off_suffix"], int(at_ms)))
        else:
            # voice-layer SessionProtocol signature: event object with heard_prefix / cut_off_suffix
            await maybe_await(fn(event))
        return BargeInOutcome(
            stopped=True,
            stop_latency_ms=(time.perf_counter() - t0) * 1000,
            heard_text=str(event["heard_prefix"]),
            cutoff_text=str(event["cut_off_suffix"]),
        )

    async def end_call(self) -> Any:
        fn = getattr(self.session, "end_call", None)
        return await maybe_await(fn()) if fn else None

    def executed_tools(self) -> list[str]:
        names = list(self._executed)
        store = getattr(self.session, "store", None) or getattr(self.session, "tms", None)
        if store is not None and hasattr(store, "shipper_alerts"):
            try:
                n = len(store.shipper_alerts(self.load_id))
                if n and "notify_shipper" not in names:
                    names += ["notify_shipper"] * n
            except Exception:
                pass
        return names

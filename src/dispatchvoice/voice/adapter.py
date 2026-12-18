"""Adapter that makes the core ``DispatchSession`` fit the voice layer's expectations.

Differences handled here:

* core ``on_barge_in(heard_prefix, cut_off_suffix, barge_in_ms)`` vs the event object
  the pipeline emits;
* core ``AgentTurnResponse.reply_text`` / ``latency_breakdown_ms`` / ``tool_calls``;
* core inspector state uses ``active_facts`` / ``superseded_history`` and fact ids
  named ``fact_id``; the UI also understands the stub's ``memory.active`` shape;
* memory/RAG toggles live on the session and its harness;
* background memory consolidation is awaited before reading inspector state.
"""

from __future__ import annotations

import inspect
import json
import logging
from typing import Any

from dispatchvoice.voice.session import maybe_await, normalize_reply

log = logging.getLogger(__name__)


def _dump(x: Any) -> Any:
    if hasattr(x, "model_dump"):
        return x.model_dump(mode="json")
    if isinstance(x, list):
        return [_dump(i) for i in x]
    if isinstance(x, dict):
        return {k: _dump(v) for k, v in x.items()}
    return x


def _jsonable(x: Any) -> Any:
    """Make datetimes and pydantic objects JSON-serialisable for WebSocket frames."""
    return json.loads(json.dumps(x, default=lambda o: o.isoformat() if hasattr(o, "isoformat") else str(o)))


def _fact(f: Any) -> dict:
    d = dict(_dump(f)) if not isinstance(f, dict) else dict(f)
    if "id" not in d and "fact_id" in d:
        d["id"] = d["fact_id"]
    d.setdefault("status", "active")
    if "source" not in d:
        d["source"] = d.get("source_call_id") or ""
    if "recorded_at" not in d:
        d["recorded_at"] = d.get("updated_at") or d.get("created_at") or ""
    return d


def normalize_inspector(state: Any) -> dict:
    s = _dump(state)
    if not isinstance(s, dict):
        return {"state": str(s)}
    s = dict(s)
    if "memory" not in s and ("active_facts" in s or "superseded_history" in s):
        active = [_fact(f) for f in s.get("active_facts") or []]
        hist = [_fact(f) for f in s.get("superseded_history") or []]
        s["memory"] = {"active": active, "superseded": hist, "facts": active + hist}
    elif isinstance(s.get("memory"), dict):
        m = dict(s["memory"])
        for k in ("active", "superseded", "facts"):
            if isinstance(m.get(k), list):
                m[k] = [_fact(f) for f in m[k]]
        s["memory"] = m
    lr = s.get("last_response")
    if "rag_hits" not in s and isinstance(lr, dict):
        s["rag_hits"] = lr.get("rag_hits") or []
    if isinstance(s.get("rag_hits"), list):
        s["rag_hits"] = [_rag_hit(h) for h in s["rag_hits"]]
    return s


def _rag_hit(h: Any) -> dict:
    d = dict(_dump(h)) if not isinstance(h, dict) else dict(h)
    if "rrf_score" not in d and "score" in d:
        d["rrf_score"] = d["score"]
    if "section" not in d and d.get("source_section"):
        d["section"] = d["source_section"]
    if "citation" not in d:
        title = d.get("title") or d.get("doc_id") or ""
        sec = d.get("section") or ""
        d["citation"] = f"[{sec if sec else title}]"
    return d


class SessionAdapter:
    """Wraps any session object and exposes the SessionProtocol surface."""

    def __init__(self, inner: Any, driver_id: str) -> None:
        self.inner = inner
        self.driver_id = driver_id
        self.call_active = False

    def __getattr__(self, name: str) -> Any:
        return getattr(self.inner, name)

    async def _collect(self, resp: Any) -> None:
        fn = getattr(self.inner, "collect_memory_writes", None)
        if fn is not None and resp is not None and not isinstance(resp, (str, dict)):
            try:
                await maybe_await(fn(resp))
            except Exception as exc:  # pragma: no cover
                log.debug("collect_memory_writes failed: %s", exc)

    def _turn_dict(self, resp: Any) -> dict:
        d = normalize_reply(resp)
        if isinstance(d.get("rag_hits"), list):
            d["rag_hits"] = [_rag_hit(h) for h in d["rag_hits"]]
        if d.get("memory_writes"):
            d["memory_update"] = _jsonable(_dump(d["memory_writes"]))
        lat = d.get("latency")
        if isinstance(lat, dict) and "memory_rag_ms" not in lat:
            mem = [
                v
                for k, v in lat.items()
                if isinstance(v, (int, float))
                and any(s in k for s in ("memory", "retrieval", "rag", "prefetch", "profile"))
            ]
            if mem:
                d["latency"] = dict(lat, memory_rag_ms=round(sum(mem), 2))
        return d

    async def start_call(self, driver_id: str) -> dict:
        resp = await maybe_await(self.inner.start_call(driver_id))
        self.call_active = True
        d = self._turn_dict(resp)
        d["inspector"] = self.get_inspector_state()
        return d

    async def on_partial_transcript(self, text: str) -> Any:
        fn = getattr(self.inner, "on_partial_transcript", None)
        if fn is None:
            return None
        return await maybe_await(fn(text))

    async def handle_utterance(self, text: str) -> dict:
        resp = await maybe_await(self.inner.handle_utterance(text))
        await self._collect(resp)
        d = self._turn_dict(resp)
        d["inspector"] = self.get_inspector_state()
        return d

    async def on_barge_in(self, event: Any) -> Any:
        fn = getattr(self.inner, "on_barge_in", None)
        if fn is None:
            return None
        heard = getattr(event, "heard_prefix", None)
        cut = getattr(event, "cut_off_suffix", None)
        ms = getattr(event, "stop_latency_ms", 0)
        if isinstance(event, dict):
            heard, cut, ms = (
                event.get("heard_prefix", ""),
                event.get("cut_off_suffix", ""),
                event.get("stop_latency_ms", 0),
            )
        try:
            params = [
                p
                for p in inspect.signature(fn).parameters.values()
                if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)
            ]
        except (TypeError, ValueError):
            params = []
        if len(params) >= 3:
            return await maybe_await(fn(heard or "", cut or "", int(round(ms or 0))))
        return await maybe_await(fn(event))

    async def end_call(self) -> dict:
        ep = await maybe_await(self.inner.end_call())
        self.call_active = False
        d = _dump(ep)
        if d is None:
            return {}
        if not isinstance(d, dict):
            return {"summary": str(d)}
        return d

    def _set_flag(self, name: str, enabled: bool) -> None:
        setattr(self.inner, name, bool(enabled))
        for holder in (getattr(self.inner, "harness", None), getattr(self.inner, "engine", None)):
            if holder is not None and hasattr(holder, name):
                try:
                    setattr(holder, name, bool(enabled))
                except Exception:  # pragma: no cover
                    pass

    def set_memory_enabled(self, enabled: bool) -> None:
        fn = getattr(self.inner, "set_memory_enabled", None)
        if fn is not None:
            fn(enabled)
        else:
            self._set_flag("memory_enabled", enabled)

    def set_rag_enabled(self, enabled: bool) -> None:
        fn = getattr(self.inner, "set_rag_enabled", None)
        if fn is not None:
            fn(enabled)
        else:
            self._set_flag("rag_enabled", enabled)

    def get_inspector_state(self) -> dict:
        fn = getattr(self.inner, "get_inspector_state", None)
        if fn is None:
            return {}
        try:
            params = inspect.signature(fn).parameters
            st = fn(driver_id=self.driver_id) if "driver_id" in params else fn()
        except Exception as exc:
            log.debug("inspector failed: %s", exc)
            return {"error": str(exc)}
        out = normalize_inspector(st)
        out.setdefault("memory_enabled", getattr(self.inner, "memory_enabled", True))
        out.setdefault("rag_enabled", getattr(self.inner, "rag_enabled", True))
        out.setdefault("engine", "core")
        return out

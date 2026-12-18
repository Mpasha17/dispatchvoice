"""Full audio-pipeline eval target.

Streams synthesized, road-noise-mixed 16 kHz driver WAVs through the real
voice pipeline (Silero/energy VAD -> STT -> DispatchSession -> TTS) and
simulates barge-in by feeding the interrupting driver's audio while the agent
reply is still playing, so playback stop and heard/cut-off tracking are
exercised end to end.

STT choices (stt argument):
* mock   - scripted STT that returns the scenario's reference text. Tests
           VAD, endpointing, barge-in, memory/RAG and TTS deterministically
           and offline. The audio still flows through the pipeline.
* faster - local faster-whisper on the noisy audio (real WER effects).
* groq   - Groq Whisper (needs GROQ_API_KEY).
"""

from __future__ import annotations

import asyncio
import time
import wave
from pathlib import Path
from typing import Any

from dispatchvoice.eval.targets import (
    BargeInOutcome,
    SessionTarget,
    TurnOutcome,
    isolate_store,
    make_core_session,
    maybe_await,
    normalize_outcome,
)

FRAME_SAMPLES = 512
SILENCE_TAIL_MS = 2200


def _wav_pcm16(path: str | Path) -> bytes:
    with wave.open(str(path), "rb") as w:
        if w.getframerate() != 16000 or w.getnchannels() != 1:
            raise ValueError(f"{path}: expected 16 kHz mono WAV")
        return w.readframes(w.getnframes())


def _silence(ms: float) -> bytes:
    return bytes(2 * int(16000 * ms / 1000))


class AudioPipelineTarget:
    supports_audio = True

    def __init__(
        self,
        config: str = "full",
        *,
        stt: str = "mock",
        tts: str = "local",
        session_factory: Any = None,
        llm_backend: str = "mock",
        realtime_barge_in: bool = True,
    ) -> None:
        self.config = config
        self.stt_kind = stt
        self.tts_kind = tts
        self.session_factory = session_factory
        self.llm_backend = llm_backend
        self.realtime_barge_in = realtime_barge_in
        self.name = f"audio_pipeline:{config}:stt={stt}"
        self.pipeline: Any = None
        self.session: Any = None
        self.inner: Any = None
        self.events: list[dict[str, Any]] = []
        self._tools = SessionTarget(config)  # reuse tool bookkeeping

    async def _emit(self, kind: str, payload: Any) -> None:
        if kind == "json" and isinstance(payload, dict):
            self.events.append(dict(payload))

    def _make_session(self, driver_id: str) -> tuple[Any, Any]:
        if self.session_factory is not None:
            inner = self.session_factory(driver_id=driver_id, config=self.config)
        else:
            try:
                inner = make_core_session(self.config, llm_backend=self.llm_backend)
            except Exception:
                from dispatchvoice.voice.session import StubDispatchSession

                inner = StubDispatchSession(driver_id=driver_id, memory_enabled=self.config != "no_memory",
                                            rag_enabled=self.config != "no_rag")
        isolate_store(inner)
        try:
            from dispatchvoice.voice.adapter import SessionAdapter

            return SessionAdapter(inner, driver_id), inner
        except Exception:
            return inner, inner

    async def reset_scenario(self, driver_id: str, load_id: str | None) -> None:
        from dispatchvoice.voice.pipeline import VoiceCallPipeline
        from dispatchvoice.voice.stt import MockSTT, create_stt
        from dispatchvoice.voice.tts import LocalFallbackTTS, create_tts
        from dispatchvoice.voice.vad import create_vad

        await self.end_call()
        self.driver_id = driver_id
        self.load_id = load_id
        self._tools._executed, self._tools._seen_tool_ids = [], set()
        self.session, self.inner = self._make_session(driver_id)
        self._tools.session = self.inner
        self._tools.load_id = load_id
        stt = MockSTT() if self.stt_kind == "mock" else create_stt(self.stt_kind)
        tts = LocalFallbackTTS() if self.tts_kind == "local" else create_tts(self.tts_kind)
        self.pipeline = VoiceCallPipeline(self.session, create_vad("auto"), stt, tts, self._emit, driver_id)
        self.events = []

    async def start_call(self, driver_id: str, load_id: str | None) -> Any:
        res = await self.pipeline.start_call()
        await self.pipeline.wait_for_reply()
        await maybe_await(self.pipeline.playback_done(None))  # eval "client" heard the greeting
        return res

    async def end_call(self) -> Any:
        if self.pipeline is not None and getattr(self.pipeline, "call_active", False):
            return await self.pipeline.end_call()
        return None

    def _collect_turn(self, since: int) -> TurnOutcome:
        reply = ""
        transcript = None
        rag: list[dict[str, Any]] = []
        tools: list[dict[str, Any]] = []
        pending = None
        lat: dict[str, float] = {}
        for ev in self.events[since:]:
            t = ev.get("type")
            if t == "agent_reply" and not ev.get("greeting"):
                reply = str(ev.get("text") or "")
            elif t == "final_transcript":
                transcript = str(ev.get("text") or "")
            elif t == "rag_hits" and not ev.get("speculative"):
                rag = [dict(h) if isinstance(h, dict) else {"title": str(h)} for h in (ev.get("hits") or [])]
            elif t == "tool_confirmation":
                c = ev.get("confirmation")
                items = c if isinstance(c, list) else [c]
                for it in items:
                    if it is None:
                        continue
                    d = it.model_dump() if hasattr(it, "model_dump") else (it if isinstance(it, dict) else {})
                    tools.append(dict(d))
                    if str(d.get("status", "")) == "pending_confirmation":
                        pending = dict(d)
            elif t == "latency_metrics":
                m = ev.get("metrics") or {}
                for k_out, keys in {
                    "stt_ms": ("stt_ms",),
                    "memory_rag_ms": ("memory_rag_ms",),
                    "llm_ms": ("llm_ms",),
                    "ttfa_ms": ("ttfa_ms",),
                    "total_ms": ("session_ms",),
                }.items():
                    for k in keys:
                        if isinstance(m.get(k), (int, float)):
                            lat[k_out] = float(m[k])
        last = getattr(self.inner, "last_response", None)
        if last is not None:
            o = normalize_outcome(last)
            rag = rag or o.rag_hits
            tools = tools or o.tool_calls
            pending = pending or o.pending_confirmation
            if not reply:
                reply = o.reply
            for k, v in o.latency_ms.items():
                lat.setdefault(k, v)
        out = TurnOutcome(reply=reply, latency_ms=lat, rag_hits=rag, tool_calls=tools,
                          pending_confirmation=pending, transcript=transcript)
        self._tools._record_tools(out)
        return out

    async def _feed(self, pcm: bytes, realtime: bool) -> None:
        step = FRAME_SAMPLES * 2
        for i in range(0, len(pcm), step):
            await self.pipeline.feed_audio(pcm[i : i + step])
            if realtime:
                await asyncio.sleep(FRAME_SAMPLES / 16000.0)

    async def driver_says(self, text: str, audio_path: str | None = None) -> TurnOutcome:
        p = self.pipeline
        await p.wait_for_reply()
        await maybe_await(p.playback_done(None))
        since = len(self.events)
        if hasattr(p.stt, "push"):
            p.stt.push(text)
        if audio_path is None:
            await p.text_turn(text)
        else:
            await self._feed(_wav_pcm16(audio_path) + _silence(SILENCE_TAIL_MS), realtime=False)
        await asyncio.sleep(0)
        await p.wait_for_reply()
        return self._collect_turn(since)

    async def barge_in(self, at_ms: int, driver_text: str, audio_path: str | None = None) -> BargeInOutcome:
        p = self.pipeline
        t_wait = time.perf_counter()
        while p.tracker.first_sent_at_ms is None and time.perf_counter() - t_wait < 5:
            await asyncio.sleep(0.005)
        await p.wait_for_reply()
        first = p.tracker.first_sent_at_ms
        if first is not None and self.realtime_barge_in:
            target = first + p.tracker.client_buffer_ms + at_ms
            delay = (target - time.perf_counter() * 1000) / 1000
            if delay > 0:
                await asyncio.sleep(delay)
        p.playback_progress(float(at_ms), p.tracker.reply_id)
        since = len(self.events)
        if hasattr(p.stt, "push"):
            p.stt.push(driver_text)
        if audio_path is not None:
            # real time so the playback tracker sees the interruption mid-playback
            await self._feed(_wav_pcm16(audio_path) + _silence(SILENCE_TAIL_MS), realtime=True)
        else:
            await p.text_turn(driver_text)
        await p.wait_for_reply()
        ev = None
        for e in self.events[since:]:
            if e.get("type") == "barge_in_ack" and e.get("active"):
                ev = e
                break
        last = getattr(p, "last_barge_in", None)
        stop_ms: float | None = None
        if ev is not None and isinstance(ev.get("stop_latency_ms"), (int, float)):
            stop_ms = float(ev["stop_latency_ms"])
        elif last is not None and getattr(last, "stop_latency_ms", None) is not None:
            stop_ms = float(last.stop_latency_ms)
        heard = str((ev or {}).get("heard_prefix", getattr(last, "heard_prefix", "")) or "")
        cut = str((ev or {}).get("cut_off_suffix", getattr(last, "cut_off_suffix", "")) or "")
        out = self._collect_turn(since)
        return BargeInOutcome(
            stopped=ev is not None,
            stop_latency_ms=stop_ms,
            heard_text=heard,
            cutoff_text=cut,
            outcome=out if (out.reply or out.transcript) else None,
        )

    def executed_tools(self) -> list[str]:
        return self._tools.executed_tools()


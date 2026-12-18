"""VoiceCallPipeline: VAD -> partial STT -> session prefetch -> final STT ->
session turn -> sentence-chunked TTS -> barge-in tracking, with per-stage
latency telemetry.

The pipeline talks to the outside world only through an ``emit`` callback::

    async def emit(kind: str, payload: dict | bytes) -> None

``kind`` is ``"json"`` (payload is an event dict) or ``"audio"`` (payload is
16 kHz mono int16 PCM bytes). The web server maps these onto a WebSocket.
"""

from __future__ import annotations

import asyncio
import logging
import re
import time
from collections.abc import Awaitable, Callable
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np

from dispatchvoice.voice.audio import duration_ms
from dispatchvoice.voice.barge_in import BargeInEvent, PlaybackTracker
from dispatchvoice.voice.session import SessionProtocol, call_session, normalize_reply
from dispatchvoice.voice.stt import STTBackend
from dispatchvoice.voice.tts import TTSBackend
from dispatchvoice.voice.vad import (
    FRAME_MS,
    EndpointConfig,
    EndpointDetector,
    FrameBuffer,
    FrameVAD,
    frame_to_float,
)

log = logging.getLogger(__name__)

Emit = Callable[[str, Any], Awaitable[None]]


def _now_ms() -> float:
    return time.perf_counter() * 1000.0


@dataclass
class CallLatency:
    turn_id: int = 0
    input: str = "audio"  # audio | text
    vad_endpoint_ms: float | None = None
    stt_ms: float | None = None
    memory_rag_ms: float | None = None
    llm_ms: float | None = None
    session_ms: float | None = None
    tts_first_chunk_ms: float | None = None
    ttfa_ms: float | None = None
    tts_total_ms: float | None = None
    barge_in_stop_ms: float | None = None
    stt_backend: str = ""
    tts_backend: str = ""

    def to_dict(self) -> dict:
        d = asdict(self)
        for k, v in d.items():
            if isinstance(v, float):
                d[k] = round(v, 1)
        return d


@dataclass
class PipelineConfig:
    partial_interval_ms: float = 900.0
    partials_enabled: bool = True
    barge_in_enabled: bool = True
    barge_in_prob: float = 0.6
    barge_in_speech_ms: float = 192.0
    preroll_ms: float = 320.0
    endpoint: EndpointConfig = field(default_factory=EndpointConfig)


class VoiceCallPipeline:
    """One live call for one driver."""

    def __init__(
        self,
        session: SessionProtocol,
        vad: FrameVAD,
        stt: STTBackend,
        tts: TTSBackend,
        emit: Emit,
        driver_id: str = "D-101",
        config: PipelineConfig | None = None,
    ) -> None:
        self.session = session
        self.vad = vad
        self.stt = stt
        self.tts = tts
        self.emit = emit
        self.driver_id = driver_id
        self.config = config or PipelineConfig()
        self.frames = FrameBuffer()
        self.endpoint = EndpointDetector(self.config.endpoint)
        self.tracker = PlaybackTracker()
        self.call_active = False
        self.turn_id = 0
        self.reply_id = 0
        self.last_latency: CallLatency | None = None
        self.latencies: list[CallLatency] = []
        self.last_barge_in: BargeInEvent | None = None

        # user turn buffers
        self._preroll = bytearray()
        self._utt = bytearray()
        self._preroll_max = int(16000 * 2 * self.config.preroll_ms / 1000.0)

        # partial STT
        self._partial_task: asyncio.Task | None = None
        self._last_partial_at_ms = 0.0
        self._last_partial_text = ""

        # reply generation
        self._reply_task: asyncio.Task | None = None
        self._reply_lock = asyncio.Lock()

        # barge-in
        self._bi_run_ms = 0.0
        self._bi_audio = bytearray()
        self._last_vad_state: str | None = None
        self._lock = asyncio.Lock()

    # ------------------------------------------------------------------ helpers
    async def _event(self, type_: str, **payload: Any) -> None:
        await self.emit("json", {"type": type_, **payload})

    async def _audio(self, pcm: bytes) -> None:
        await self.emit("audio", pcm)

    def _cancel_partial(self) -> None:
        if self._partial_task and not self._partial_task.done():
            self._partial_task.cancel()
        self._partial_task = None

    # ------------------------------------------------------------------ call lifecycle
    async def start_call(self) -> dict:
        self.call_active = True
        self.vad.reset()
        self.endpoint.reset_clock()
        self.frames.clear()
        res = normalize_reply(
            await call_session(self.session, "start_call", self.driver_id, default={"reply": ""})
        )
        await self._event(
            "call_started", driver_id=self.driver_id, stt=self.stt.name, tts=self.tts.name, vad=self.vad.name
        )
        if res.get("reply"):
            greeting = str(res["reply"])
            await self._speak(
                speech_text(greeting),
                CallLatency(turn_id=0, input="start"),
                turn_end_ms=_now_ms(),
                display_text=greeting,
            )
        await self._emit_inspector(res.get("inspector"))
        return res

    async def end_call(self) -> dict:
        self.call_active = False
        self._cancel_partial()
        await self._cancel_reply()
        summary = await call_session(self.session, "end_call", default={})
        if hasattr(summary, "model_dump"):
            summary = summary.model_dump()
        if not isinstance(summary, dict):
            summary = {"summary": str(summary)} if summary is not None else {}
        await self._event("call_summary", summary=summary)
        return summary

    async def _emit_inspector(self, state: Any = None) -> None:
        if state is None:
            state = await call_session(self.session, "get_inspector_state", default={})
        if hasattr(state, "model_dump"):
            state = state.model_dump()
        if not isinstance(state, dict):
            state = {"state": str(state)}
        await self._event("inspector_state", state=state)
        if state.get("rag_hits") is not None:
            await self._event("rag_hits", hits=state.get("rag_hits") or [])

    # ------------------------------------------------------------------ inbound audio
    async def feed_audio(self, pcm: bytes) -> None:
        async with self._lock:
            for frame in self.frames.push(pcm):
                await self._process_frame(frame)

    async def _process_frame(self, frame: bytes) -> None:
        prob = self.vad.process(frame_to_float(frame))
        playing = self._agent_audible()

        if playing and self.config.barge_in_enabled:
            await self._check_barge_in(frame, prob)
            return

        events = self.endpoint.process(prob)
        if self.endpoint.in_turn:
            self._utt.extend(frame)
        else:
            self._preroll.extend(frame)
            if len(self._preroll) > self._preroll_max:
                del self._preroll[: len(self._preroll) - self._preroll_max]

        state = "speech" if self.endpoint.speaking else ("pause" if self.endpoint.in_turn else "silence")
        if state != self._last_vad_state:
            self._last_vad_state = state
            await self._event(
                "vad_state",
                state=state,
                prob=round(prob, 3),
                level=round(float(np.sqrt(np.mean(np.square(frame_to_float(frame))))), 4),
            )
        elif self.endpoint.frames_seen % 4 == 0:
            await self._event(
                "vad_state",
                state=state,
                prob=round(prob, 3),
                level=round(float(np.sqrt(np.mean(np.square(frame_to_float(frame))))), 4),
                heartbeat=True,
            )

        for ev in events:
            if ev.kind == "speech_start" and not self._utt:
                self._utt = bytearray(self._preroll)
                self._preroll.clear()
            elif ev.kind == "speech_start":
                self._last_partial_at_ms = self.endpoint.clock_ms
            elif ev.kind == "end_of_turn":
                await self._finish_turn(ev.silence_ms, ev.reason)

        if (
            self.config.partials_enabled
            and self.endpoint.in_turn
            and self.endpoint.speech_ms >= 600
            and (self._partial_task is None or self._partial_task.done())
            and self.endpoint.clock_ms - self._last_partial_at_ms >= self.config.partial_interval_ms
        ):
            self._last_partial_at_ms = self.endpoint.clock_ms
            snapshot = bytes(self._utt)
            self._partial_task = asyncio.create_task(self._run_partial(snapshot))

    async def _run_partial(self, pcm: bytes) -> None:
        try:
            tr = await self.stt.transcribe(pcm, partial=True)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            log.warning("partial STT failed: %s", exc)
            return
        text = tr.text.strip()
        if not text or text == self._last_partial_text or not self.endpoint.in_turn:
            return
        self._last_partial_text = text
        self.endpoint.set_partial(text)
        await self._event("partial_transcript", text=text, stt_ms=round(tr.latency_ms, 1), backend=tr.backend)
        try:
            pre = await call_session(self.session, "on_partial_transcript", text, default=None)
            pre = normalize_reply(pre) if pre is not None and not isinstance(pre, dict) else pre
            if isinstance(pre, dict) and pre.get("rag_hits"):
                await self._event("rag_hits", hits=pre["rag_hits"], speculative=True)
        except Exception as exc:  # speculative path must never break the call
            log.debug("on_partial_transcript failed: %s", exc)

    async def _finish_turn(self, silence_ms: float, reason: str) -> None:
        turn_end_ms = _now_ms()
        self._cancel_partial()
        pcm = bytes(self._utt)
        self._utt.clear()
        self._last_partial_text = ""
        speech_ms = self.endpoint.speech_ms
        self.endpoint.speech_ms = 0.0
        if duration_ms(pcm) < self.config.endpoint.min_utterance_ms or speech_ms < 100:
            return
        lat = CallLatency(turn_id=self.turn_id + 1, input="audio")
        lat.vad_endpoint_ms = silence_ms
        t0 = _now_ms()
        try:
            tr = await self.stt.transcribe(pcm, partial=False)
            text = tr.text.strip()
            lat.stt_backend = tr.backend
        except Exception as exc:
            log.warning("final STT failed: %s", exc)
            await self._event("error", message=f"speech recognition failed: {type(exc).__name__}")
            return
        lat.stt_ms = _now_ms() - t0
        if not text:
            return
        await self._event(
            "final_transcript",
            text=text,
            stt_ms=round(lat.stt_ms, 1),
            endpoint_silence_ms=round(silence_ms, 1),
            endpoint_reason=reason,
            audio_ms=round(duration_ms(pcm), 1),
        )
        await self._handle_turn(text, lat, turn_end_ms)

    # ------------------------------------------------------------------ turns
    async def text_turn(self, text: str) -> None:
        text = (text or "").strip()
        if not text:
            return
        if self._agent_audible():
            await self.barge_in(source="text")
        await self._event("final_transcript", text=text, source="text", stt_ms=0.0)
        lat = CallLatency(turn_id=self.turn_id + 1, input="text", stt_ms=0.0)
        await self._handle_turn(text, lat, _now_ms())

    async def _handle_turn(self, text: str, lat: CallLatency, turn_end_ms: float) -> None:
        self.turn_id += 1
        lat.turn_id = self.turn_id
        t0 = _now_ms()
        try:
            res = normalize_reply(
                await call_session(self.session, "handle_utterance", text, default={"reply": ""})
            )
        except Exception as exc:
            log.exception("session.handle_utterance failed")
            await self._event("error", message=f"agent failed: {type(exc).__name__}")
            return
        lat.session_ms = _now_ms() - t0
        inner = res.get("latency") if isinstance(res.get("latency"), dict) else res.get("latencies")
        if isinstance(inner, dict):
            lat.memory_rag_ms = _pick(inner, "memory_rag_ms", "memory_ms", "retrieval_ms")
            lat.llm_ms = _pick(inner, "llm_ms", "generation_ms")
        if lat.llm_ms is None and lat.session_ms is not None:
            # core reports total session time; attribute the rest to response generation
            lat.llm_ms = max(0.0, lat.session_ms - (lat.memory_rag_ms or 0.0))
        if lat.memory_rag_ms is None and lat.llm_ms is None:
            lat.llm_ms = lat.session_ms
        reply = str(res.get("reply") or "")
        spoken = res.get("spoken_reply")
        spoken = str(spoken) if isinstance(spoken, str) and spoken.strip() else speech_text(reply)
        await self._event(
            "agent_reply",
            text=reply,
            spoken_text=spoken or reply,
            reply_id=self.reply_id + 1,
            turn_id=self.turn_id,
        )
        tc = res.get("tool_confirmation") or res.get("tool_confirmations")
        if tc:
            await self._event("tool_confirmation", confirmation=tc)
        if res.get("memory_update") is not None:
            await self._event("memory_update", memory=res.get("memory_update"))
        if res.get("rag_hits") is not None:
            await self._event("rag_hits", hits=res.get("rag_hits") or [])
        if reply:
            await self._speak(spoken or reply, lat, turn_end_ms, display_text=reply)
        else:
            await self._emit_latency(lat)
        await self._emit_inspector(res.get("inspector"))

    async def _speak(
        self, text: str, lat: CallLatency, turn_end_ms: float, display_text: str | None = None
    ) -> None:
        await self._cancel_reply()
        self.reply_id += 1
        rid = self.reply_id
        self.tracker.start_reply(rid, text)
        self._bi_run_ms = 0.0
        self._bi_audio.clear()
        if lat.turn_id == 0 or lat.input == "start":
            await self._event(
                "agent_reply",
                text=display_text or text,
                spoken_text=text,
                reply_id=rid,
                turn_id=0,
                greeting=True,
            )
        self._reply_task = asyncio.create_task(self._stream_reply(rid, text, lat, turn_end_ms))

    async def wait_for_reply(self) -> None:
        """Wait until the current reply has finished streaming (tests / text mode)."""
        task = self._reply_task
        if task is not None:
            try:
                await asyncio.shield(task)
            except asyncio.CancelledError:
                pass

    async def _stream_reply(self, rid: int, text: str, lat: CallLatency, turn_end_ms: float) -> None:
        t_tts = _now_ms()
        idx = 0
        try:
            await self._event("audio_start", reply_id=rid, format="pcm16", sample_rate=16000, text=text)
            async for chunk in self.tts.stream(text):
                if self.tracker.cancelled or rid != self.reply_id:
                    break
                now = _now_ms()
                meta = self.tracker.add_chunk(
                    chunk.index, chunk.text, chunk.char_start, chunk.char_end, chunk.duration_ms, now_ms=now
                )
                lat.tts_backend = chunk.backend
                if idx == 0:
                    lat.tts_first_chunk_ms = now - t_tts
                    lat.ttfa_ms = now - turn_end_ms
                await self._event(
                    "audio_chunk",
                    reply_id=rid,
                    index=chunk.index,
                    text=chunk.text,
                    char_start=chunk.char_start,
                    char_end=chunk.char_end,
                    start_ms=round(meta.start_ms, 1),
                    duration_ms=round(chunk.duration_ms, 1),
                    format="pcm16",
                    sample_rate=16000,
                    is_last=chunk.is_last,
                )
                await self._audio(chunk.pcm)
                idx += 1
            self.tracker.mark_generation_done()
            lat.tts_total_ms = _now_ms() - t_tts
            if not self.tracker.cancelled:
                await self._event(
                    "audio_end",
                    reply_id=rid,
                    chunks=idx,
                    total_duration_ms=round(self.tracker.total_duration_ms, 1),
                )
            await self._emit_latency(lat)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            log.exception("TTS streaming failed")
            await self._event("error", message=f"tts failed: {type(exc).__name__}")

    async def _emit_latency(self, lat: CallLatency) -> None:
        self.last_latency = lat
        self.latencies.append(lat)
        await self._event("latency_metrics", metrics=lat.to_dict())

    async def _cancel_reply(self) -> None:
        task = self._reply_task
        if task is not None and not task.done():
            task.cancel()
            try:
                await task
            except (asyncio.CancelledError, Exception):
                pass
        self._reply_task = None

    # ------------------------------------------------------------------ barge-in
    def _agent_audible(self) -> bool:
        return self.tracker.is_playing()

    def agent_speaking(self) -> bool:
        return self._agent_audible()

    async def _check_barge_in(self, frame: bytes, prob: float) -> None:
        self._bi_audio.extend(frame)
        if prob >= self.config.barge_in_prob:
            self._bi_run_ms += FRAME_MS
        else:
            self._bi_run_ms = 0.0
            if len(self._bi_audio) > self._preroll_max:
                del self._bi_audio[: len(self._bi_audio) - self._preroll_max]
        if self._last_vad_state != "agent_speaking":
            self._last_vad_state = "agent_speaking"
            await self._event("vad_state", state="agent_speaking", prob=round(prob, 3))
        if self._bi_run_ms >= self.config.barge_in_speech_ms:
            detected_at = _now_ms() - self._bi_run_ms  # speech onset
            audio = bytes(self._bi_audio)
            self._bi_run_ms = 0.0
            self._bi_audio.clear()
            await self.barge_in(source="vad", detected_at_ms=detected_at)
            # the interrupting speech becomes the start of the driver's next turn
            self.endpoint.reset()
            self.endpoint.in_turn = True
            self.endpoint.speaking = True
            self.endpoint.turn_start_ms = self.endpoint.clock_ms
            self.endpoint.speech_ms = self.config.barge_in_speech_ms
            self._utt = bytearray(audio)
            self._last_vad_state = "speech"
            await self._event("vad_state", state="speech", prob=round(prob, 3))

    async def barge_in(
        self,
        source: str = "client",
        played_ms: float | None = None,
        detected_at_ms: float | None = None,
    ) -> BargeInEvent | None:
        detected = _now_ms() if detected_at_ms is None else detected_at_ms
        if not self.tracker.active and (self._reply_task is None or self._reply_task.done()):
            await self._event("barge_in_ack", active=False, source=source)
            return None
        rid = self.tracker.reply_id
        if played_ms is not None:
            self.tracker.report_progress(played_ms, rid)
            played = float(played_ms)
        else:
            played = self.tracker.estimated_played_ms(prefer_client=source != "vad" or True)
        heard, cut, frac = self.tracker.split_at(played)
        self.tracker.cancel()
        await self._cancel_reply()
        await self._event("stop_playback", reply_id=rid)
        stopped = _now_ms()
        ev = BargeInEvent(
            heard_prefix=heard,
            cut_off_suffix=cut,
            stop_latency_ms=max(0.0, stopped - detected),
            played_ms=played,
            reply_id=rid,
            full_text=self.tracker.full_text,
            source=source,
            heard_fraction=frac,
            detected_at_ms=detected,
        )
        self.last_barge_in = ev
        if self.last_latency is not None:
            self.last_latency.barge_in_stop_ms = ev.stop_latency_ms
        try:
            await call_session(self.session, "on_barge_in", ev, default=None)
        except Exception as exc:
            log.warning("session.on_barge_in failed: %s", exc)
        await self._event("barge_in_ack", active=True, **ev.to_dict())
        await self._event(
            "latency_metrics",
            metrics={"barge_in_stop_ms": round(ev.stop_latency_ms, 1), "turn_id": self.turn_id},
        )
        await self._emit_inspector()
        return ev

    def playback_progress(self, played_ms: float, reply_id: int | None = None) -> None:
        self.tracker.report_progress(played_ms, reply_id)

    async def playback_done(self, reply_id: int | None = None) -> None:
        if reply_id is None or reply_id == self.tracker.reply_id:
            self.tracker.finish()


def _pick(d: dict, *keys: str) -> float | None:
    for k in keys:
        v = d.get(k)
        if isinstance(v, (int, float)):
            return float(v)
    return None


_CITATION = re.compile(r"\s*\[[^\]\n]{1,120}\]")
_MD = re.compile(r"[*_`#]+")


def speech_text(text: str) -> str:
    """Make a reply speakable: drop bracketed citations and markdown symbols."""
    t = _CITATION.sub("", text or "")
    t = _MD.sub("", t)
    return re.sub(r"\s{2,}", " ", t).strip()

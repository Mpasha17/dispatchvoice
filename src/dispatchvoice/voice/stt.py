"""Pluggable speech-to-text backends.

* :class:`FasterWhisperSTT` - local ``tiny.en`` / ``base.en`` on CPU, no keys.
* :class:`GroqWhisperSTT` - ``whisper-large-v3-turbo`` on Groq when ``GROQ_API_KEY`` is set.
* :class:`MockSTT` - deterministic, instant, for unit tests.

Both *partial* transcripts (while the driver is still talking, used for
speculative memory/RAG prefetch and endpointing) and *final* turn transcripts
are supported through the same :class:`STTBackend` interface.
"""

from __future__ import annotations

import asyncio
import io
import logging
import os
import time
from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable

import numpy as np

from dispatchvoice.voice.audio import SAMPLE_RATE, duration_ms, pcm16_to_float, pcm16_to_wav

log = logging.getLogger(__name__)


def clean_transcript(text: str) -> str:
    """Collapse Whisper repetition loops ("this is dispatch, this is dispatch, ...").

    Whisper occasionally loops on short or noisy clips. If a 1-6 word phrase
    repeats 3+ times in a row, keep a single copy.
    """

    t = (text or "").strip()
    if not t:
        return ""
    words = t.split()
    changed = True
    while changed and len(words) >= 3:
        changed = False
        norm = [w.lower().strip(",.!?;:") for w in words]
        for n in range(1, 7):
            i = 0
            while i + 3 * n <= len(words):
                unit = norm[i : i + n]
                reps = 1
                while norm[i + reps * n : i + (reps + 1) * n] == unit:
                    reps += 1
                if reps >= 3:
                    del words[i + n : i + reps * n]
                    norm = [w.lower().strip(",.!?;:") for w in words]
                    changed = True
                else:
                    i += 1
    return " ".join(words)


# Bias Whisper toward freight vocabulary without forcing words into the output.
FREIGHT_PROMPT = (
    "Freight dispatch check call. Driver, load number, ETA, dock, detention, "
    "lumper, reefer, bill of lading, gate, trailer, shipper, receiver."
)


@dataclass
class Transcript:
    text: str
    is_final: bool
    latency_ms: float = 0.0
    backend: str = ""
    audio_ms: float = 0.0
    language: str = "en"
    segments: list[dict] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "text": self.text,
            "is_final": self.is_final,
            "latency_ms": round(self.latency_ms, 1),
            "backend": self.backend,
            "audio_ms": round(self.audio_ms, 1),
        }


@runtime_checkable
class STTBackend(Protocol):
    name: str

    async def transcribe(self, pcm: bytes, *, partial: bool = False) -> Transcript: ...


class MockSTT:
    """Returns scripted transcripts in order; falls back to a duration-based stub."""

    name = "mock"

    def __init__(self, script: list[str] | None = None, delay_ms: float = 0.0) -> None:
        self.script = list(script or [])
        self.delay_ms = delay_ms
        self.calls: list[tuple[bool, float]] = []
        self._current: str | None = None

    def push(self, text: str) -> None:
        self.script.append(text)

    async def transcribe(self, pcm: bytes, *, partial: bool = False) -> Transcript:
        t0 = time.perf_counter()
        if self.delay_ms:
            await asyncio.sleep(self.delay_ms / 1000.0)
        ms = duration_ms(pcm)
        self.calls.append((partial, ms))
        if self._current is None:
            self._current = self.script.pop(0) if self.script else f"[mock audio {ms:.0f} ms]"
        text = self._current
        if partial:
            # reveal a prefix proportional to how much audio we have (cap at 4s)
            words = text.split()
            frac = min(1.0, ms / 4000.0)
            n = max(1, int(round(len(words) * frac))) if words else 0
            text = " ".join(words[:n])
        else:
            self._current = None
        return Transcript(
            text=text,
            is_final=not partial,
            latency_ms=(time.perf_counter() - t0) * 1000.0,
            backend=self.name,
            audio_ms=ms,
        )


class FasterWhisperSTT:
    """Local faster-whisper (CTranslate2) on CPU. Accepts numpy audio directly (no PyAV)."""

    def __init__(
        self,
        model_size: str = "tiny.en",
        compute_type: str = "int8",
        cpu_threads: int | None = None,
        beam_size_final: int = 1,
    ) -> None:
        self.model_size = model_size
        self.name = f"faster-whisper:{model_size}"
        self.compute_type = compute_type
        self.cpu_threads = cpu_threads or min(4, os.cpu_count() or 1)
        self.beam_size_final = beam_size_final
        self._model = None
        self._lock = asyncio.Lock()

    def load(self) -> None:
        if self._model is None:
            from faster_whisper import WhisperModel

            self._model = WhisperModel(
                self.model_size,
                device="cpu",
                compute_type=self.compute_type,
                cpu_threads=self.cpu_threads,
            )

    def _run(self, audio: np.ndarray, partial: bool) -> tuple[str, list[dict]]:
        self.load()
        assert self._model is not None
        segments, _info = self._model.transcribe(
            audio,
            language="en",
            beam_size=1 if partial else self.beam_size_final,
            vad_filter=False,
            condition_on_previous_text=False,
            without_timestamps=partial,
            initial_prompt=FREIGHT_PROMPT,
            temperature=0.0,
        )
        segs = []
        texts = []
        for s in segments:
            if partial and getattr(s, "no_speech_prob", 0.0) > 0.6 and getattr(s, "avg_logprob", 0.0) < -1.0:
                continue
            texts.append(s.text.strip())
            segs.append({"start": s.start, "end": s.end, "text": s.text.strip()})
        return clean_transcript(" ".join(t for t in texts if t)), segs

    async def transcribe(self, pcm: bytes, *, partial: bool = False) -> Transcript:
        t0 = time.perf_counter()
        audio = pcm16_to_float(pcm)
        async with self._lock:  # one decode at a time per model
            text, segs = await asyncio.to_thread(self._run, audio, partial)
        return Transcript(
            text=text,
            is_final=not partial,
            latency_ms=(time.perf_counter() - t0) * 1000.0,
            backend=self.name,
            audio_ms=duration_ms(pcm),
            segments=segs,
        )


class GroqWhisperSTT:
    """Groq-hosted Whisper (OpenAI-compatible /audio/transcriptions endpoint)."""

    name = "groq:whisper-large-v3-turbo"
    URL = "https://api.groq.com/openai/v1/audio/transcriptions"

    def __init__(
        self,
        api_key: str | None = None,
        model: str = "whisper-large-v3-turbo",
        timeout: float = 15.0,
        fallback: STTBackend | None = None,
    ) -> None:
        self.api_key = api_key or os.environ.get("GROQ_API_KEY", "")
        if not self.api_key:
            raise ValueError("GROQ_API_KEY is not set")
        self.model = model
        self.name = f"groq:{model}"
        self.timeout = timeout
        self.fallback = fallback

    async def transcribe(self, pcm: bytes, *, partial: bool = False) -> Transcript:
        import httpx

        t0 = time.perf_counter()
        wav = pcm16_to_wav(pcm, SAMPLE_RATE)
        try:
            async with httpx.AsyncClient(timeout=self.timeout) as client:
                resp = await client.post(
                    self.URL,
                    headers={"Authorization": f"Bearer {self.api_key}"},
                    files={"file": ("audio.wav", io.BytesIO(wav), "audio/wav")},
                    data={
                        "model": self.model,
                        "language": "en",
                        "response_format": "json",
                        "temperature": "0",
                        "prompt": FREIGHT_PROMPT,
                    },
                )
            resp.raise_for_status()
            text = clean_transcript(resp.json().get("text") or "")
        except Exception as exc:
            if self.fallback is None:
                raise
            log.warning("Groq STT failed (%s); falling back to %s", type(exc).__name__, self.fallback.name)
            tr = await self.fallback.transcribe(pcm, partial=partial)
            return tr
        return Transcript(
            text=text,
            is_final=not partial,
            latency_ms=(time.perf_counter() - t0) * 1000.0,
            backend=self.name,
            audio_ms=duration_ms(pcm),
        )


def create_stt(kind: str | None = None) -> STTBackend:
    """Pick an STT backend.

    ``DISPATCHVOICE_STT`` = ``mock`` | ``faster`` | ``groq`` | ``auto`` (default).
    Auto uses Groq when ``GROQ_API_KEY`` is set, otherwise local faster-whisper.
    """
    kind = (kind or os.environ.get("DISPATCHVOICE_STT") or "auto").lower()
    if kind == "mock":
        return MockSTT()
    if kind == "groq" or (kind == "auto" and os.environ.get("GROQ_API_KEY")):
        try:
            return GroqWhisperSTT(fallback=FasterWhisperSTT())
        except Exception as exc:  # pragma: no cover
            log.warning("Groq STT unavailable (%s)", exc)
    model = os.environ.get("DISPATCHVOICE_WHISPER_MODEL", "tiny.en")
    return FasterWhisperSTT(model)

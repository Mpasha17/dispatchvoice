"""Pluggable streaming text-to-speech with sentence-level chunking.

The reply is split into sentences and each sentence is synthesised separately,
so the first audio can be sent as soon as sentence one is ready (low TTFA)
instead of waiting for the whole reply.

Every yielded :class:`TTSChunk` carries 16 kHz mono int16 PCM plus the
character span of the sentence inside the full reply, which the barge-in
tracker uses to work out exactly what the driver heard.
"""

from __future__ import annotations

import asyncio
import logging
import os
import re
import time
from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Protocol

import numpy as np

from dispatchvoice.voice.audio import SAMPLE_RATE, decode_to_pcm, duration_ms, float_to_pcm16

log = logging.getLogger(__name__)

DEFAULT_VOICE = os.environ.get("DISPATCHVOICE_TTS_VOICE", "en-US-AndrewNeural")
VOICES = {
    "andrew": "en-US-AndrewNeural",
    "ava": "en-US-AvaNeural",
    "guy": "en-US-GuyNeural",
    "neerja": "en-IN-NeerjaNeural",
    "prabhat": "en-IN-PrabhatNeural",
}

_ABBREV = {"mr", "mrs", "ms", "dr", "st", "ave", "no", "approx", "eta", "e.g", "i.e", "vs", "inc", "rd"}


def split_sentences(text: str, max_chars: int = 220) -> list[tuple[str, int, int]]:
    """Split ``text`` into (sentence, char_start, char_end) spans.

    Keeps offsets into the original string so playback tracking can map audio
    time back to characters. Long sentences are further split on commas.
    """
    spans: list[tuple[str, int, int]] = []
    if not text or not text.strip():
        return spans
    start = 0
    n = len(text)
    i = 0
    while i < n:
        ch = text[i]
        if ch in ".!?\n":
            # decimals like 3.5 or abbreviations don't end a sentence
            if ch == "." and 0 < i < n - 1 and text[i - 1].isdigit() and text[i + 1].isdigit():
                i += 1
                continue
            word = re.findall(r"[\w.]+", text[max(0, i - 8) : i].lower())
            if ch == "." and word and word[-1].strip(".") in _ABBREV:
                i += 1
                continue
            j = i + 1
            while j < n and text[j] in ".!?\"')":
                j += 1
            if j >= n or text[j].isspace() or ch == "\n":
                seg = text[start:j]
                if seg.strip():
                    spans.append(
                        (seg.strip(), start + len(seg) - len(seg.lstrip()), start + len(seg.rstrip()))
                    )
                start = j
                i = j
                continue
        i += 1
    if start < n and text[start:].strip():
        seg = text[start:]
        spans.append((seg.strip(), start + len(seg) - len(seg.lstrip()), start + len(seg.rstrip())))

    out: list[tuple[str, int, int]] = []
    for s, a, b in spans:
        if len(s) <= max_chars:
            out.append((s, a, b))
            continue
        # split long sentences on commas / semicolons
        cur_a = a
        piece_start = a
        for m in re.finditer(r"[,;:]\s+", text[a:b]):
            end = a + m.end()
            if end - piece_start >= max_chars // 2:
                out.append(
                    (
                        text[piece_start:end].strip(),
                        piece_start,
                        end - len(text[piece_start:end]) + len(text[piece_start:end].rstrip()),
                    )
                )
                piece_start = end
        if piece_start < b:
            out.append((text[piece_start:b].strip(), piece_start, b))
        del cur_a
    return out


@dataclass
class TTSChunk:
    index: int
    text: str
    char_start: int
    char_end: int
    pcm: bytes
    sample_rate: int = SAMPLE_RATE
    synth_ms: float = 0.0
    backend: str = ""
    is_last: bool = False

    @property
    def duration_ms(self) -> float:
        return duration_ms(self.pcm, self.sample_rate)


class TTSBackend(Protocol):
    name: str
    audio_format: str  # "pcm16"

    def stream(self, text: str, voice: str | None = None) -> AsyncIterator[TTSChunk]: ...

    async def synthesize(self, text: str, voice: str | None = None) -> bytes: ...


class LocalFallbackTTS:
    """Offline synthetic voice: a voiced buzz shaped by the text.

    Not meant to be intelligible; it guarantees audio with a realistic
    duration (~65 ms per character, ~150 wpm) so CI and offline demos work
    without network access.
    """

    name = "local-fallback"
    audio_format = "pcm16"

    def __init__(self, ms_per_char: float = 62.0, min_ms: float = 350.0) -> None:
        self.ms_per_char = ms_per_char
        self.min_ms = min_ms

    def _synth(self, text: str, sentence_index: int) -> bytes:
        dur = max(self.min_ms, len(text) * self.ms_per_char)
        n = int(SAMPLE_RATE * dur / 1000.0)
        t = np.arange(n, dtype=np.float32) / SAMPLE_RATE
        # syllable-rate amplitude envelope (~4 Hz) over a 120 Hz buzz
        f0 = 115.0 + 10.0 * (sentence_index % 3)
        buzz = (
            0.6 * np.sin(2 * np.pi * f0 * t)
            + 0.25 * np.sin(2 * np.pi * 2 * f0 * t)
            + 0.1 * np.sin(2 * np.pi * 3 * f0 * t)
        )
        syll = 0.55 + 0.45 * np.sin(2 * np.pi * 4.2 * t - np.pi / 2) ** 2
        env = np.ones(n, dtype=np.float32)
        fade = min(n // 4, int(0.02 * SAMPLE_RATE))
        if fade > 0:
            env[:fade] = np.linspace(0, 1, fade)
            env[-fade:] = np.linspace(1, 0, fade)
        # small pause between words
        audio = 0.35 * buzz * syll * env
        tail = np.zeros(int(0.12 * SAMPLE_RATE), dtype=np.float32)  # 120 ms sentence gap
        return float_to_pcm16(np.concatenate([audio.astype(np.float32), tail]))

    async def synthesize(self, text: str, voice: str | None = None) -> bytes:
        return self._synth(text, 0)

    async def stream(self, text: str, voice: str | None = None) -> AsyncIterator[TTSChunk]:
        spans = split_sentences(text)
        for idx, (sent, a, b) in enumerate(spans):
            t0 = time.perf_counter()
            pcm = self._synth(sent, idx)
            await asyncio.sleep(0)
            yield TTSChunk(
                index=idx,
                text=sent,
                char_start=a,
                char_end=b,
                pcm=pcm,
                synth_ms=(time.perf_counter() - t0) * 1000.0,
                backend=self.name,
                is_last=idx == len(spans) - 1,
            )


class EdgeTTSBackend:
    """Microsoft Edge neural TTS (``edge-tts``), decoded to 16 kHz PCM via ffmpeg.

    Falls back to :class:`LocalFallbackTTS` per sentence if the network call
    fails, so a flaky connection never kills a call.
    """

    name = "edge-tts"
    audio_format = "pcm16"

    def __init__(
        self,
        voice: str = DEFAULT_VOICE,
        rate: str = "+8%",
        timeout: float = 12.0,
        fallback: TTSBackend | None = None,
    ) -> None:
        self.voice = VOICES.get(voice.lower(), voice)
        self.rate = rate
        self.timeout = timeout
        self.fallback = fallback if fallback is not None else LocalFallbackTTS()
        self.failures = 0

    async def synthesize_mp3(self, text: str, voice: str | None = None) -> bytes:
        import edge_tts

        v = VOICES.get((voice or self.voice).lower(), voice or self.voice)
        comm = edge_tts.Communicate(text, v, rate=self.rate)
        buf = bytearray()

        async def _collect() -> None:
            async for chunk in comm.stream():
                if chunk.get("type") == "audio" and chunk.get("data"):
                    buf.extend(chunk["data"])

        await asyncio.wait_for(_collect(), timeout=self.timeout)
        if not buf:
            raise RuntimeError("edge-tts returned no audio")
        return bytes(buf)

    async def synthesize(self, text: str, voice: str | None = None) -> bytes:
        try:
            mp3 = await self.synthesize_mp3(text, voice)
            return await asyncio.to_thread(decode_to_pcm, mp3, SAMPLE_RATE)
        except Exception as exc:
            self.failures += 1
            log.warning("edge-tts failed (%s); using local fallback", type(exc).__name__)
            return await self.fallback.synthesize(text, voice)

    async def stream(self, text: str, voice: str | None = None) -> AsyncIterator[TTSChunk]:
        spans = split_sentences(text)
        if not spans:
            return
        # Pipeline: start synthesising sentence i+1 while sentence i is being yielded.
        tasks: list[asyncio.Task] = []

        async def _one(sent: str) -> tuple[bytes, str]:
            t0 = time.perf_counter()
            try:
                mp3 = await self.synthesize_mp3(sent, voice)
                pcm = await asyncio.to_thread(decode_to_pcm, mp3, SAMPLE_RATE)
                backend = self.name
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                self.failures += 1
                log.warning("edge-tts failed (%s); using local fallback", type(exc).__name__)
                pcm = await self.fallback.synthesize(sent, voice)
                backend = self.fallback.name
            _one_ms[id(pcm)] = (time.perf_counter() - t0) * 1000.0
            return pcm, backend

        _one_ms: dict[int, float] = {}
        try:
            tasks.append(asyncio.create_task(_one(spans[0][0])))
            for idx, (sent, a, b) in enumerate(spans):
                if idx + 1 < len(spans):
                    tasks.append(asyncio.create_task(_one(spans[idx + 1][0])))
                pcm, backend = await tasks[idx]
                yield TTSChunk(
                    index=idx,
                    text=sent,
                    char_start=a,
                    char_end=b,
                    pcm=pcm,
                    synth_ms=_one_ms.get(id(pcm), 0.0),
                    backend=backend,
                    is_last=idx == len(spans) - 1,
                )
        finally:
            for t in tasks:
                if not t.done():
                    t.cancel()


def create_tts(kind: str | None = None, voice: str | None = None) -> TTSBackend:
    """``DISPATCHVOICE_TTS`` = ``edge`` | ``local`` | ``auto`` (default: edge with local fallback)."""
    kind = (kind or os.environ.get("DISPATCHVOICE_TTS") or "auto").lower()
    if kind == "local":
        return LocalFallbackTTS()
    return EdgeTTSBackend(voice=voice or DEFAULT_VOICE)

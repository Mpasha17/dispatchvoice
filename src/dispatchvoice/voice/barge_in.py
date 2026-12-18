"""Barge-in detection support and playback tracking.

The tracker knows every audio chunk queued for the driver, the text span it
voices and its duration. When the driver starts talking over the agent, the
pipeline cancels TTS generation, clears the queue, measures how long stopping
took, and asks the tracker what was actually *heard*.

Heard-time comes from the browser's ``playback_progress`` reports when they are
fresh (the browser knows exactly what the speakers played); otherwise it is
estimated from the wall clock since the first chunk was sent, modelling a
small client jitter buffer.
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field


def _now_ms() -> float:
    return time.perf_counter() * 1000.0


@dataclass
class PlaybackChunk:
    index: int
    text: str
    char_start: int
    char_end: int
    duration_ms: float
    start_ms: float = 0.0  # offset on the reply timeline
    sent_at_ms: float = 0.0

    @property
    def end_ms(self) -> float:
        return self.start_ms + self.duration_ms


@dataclass
class BargeInEvent:
    heard_prefix: str
    cut_off_suffix: str
    stop_latency_ms: float
    played_ms: float
    reply_id: int
    full_text: str = ""
    source: str = "vad"  # vad | client | text
    heard_fraction: float = 0.0
    detected_at_ms: float = 0.0

    def to_dict(self) -> dict:
        return {
            "heard_prefix": self.heard_prefix,
            "cut_off_suffix": self.cut_off_suffix,
            "stop_latency_ms": round(self.stop_latency_ms, 1),
            "played_ms": round(self.played_ms, 1),
            "reply_id": self.reply_id,
            "full_text": self.full_text,
            "source": self.source,
            "heard_fraction": round(self.heard_fraction, 3),
        }


@dataclass
class PlaybackTracker:
    """Tracks one agent reply as it is streamed and played."""

    reply_id: int = 0
    full_text: str = ""
    client_buffer_ms: float = 60.0  # assumed browser jitter buffer before playback starts
    chunks: list[PlaybackChunk] = field(default_factory=list)
    first_sent_at_ms: float | None = None
    client_played_ms: float | None = None
    client_report_at_ms: float | None = None
    generation_done: bool = False
    cancelled: bool = False
    active: bool = False
    finished_at_ms: float | None = None

    # ------------------------------------------------------------------ lifecycle
    def start_reply(self, reply_id: int, text: str) -> None:
        self.reply_id = reply_id
        self.full_text = text
        self.chunks = []
        self.first_sent_at_ms = None
        self.client_played_ms = None
        self.client_report_at_ms = None
        self.generation_done = False
        self.cancelled = False
        self.active = True
        self.finished_at_ms = None

    def add_chunk(
        self,
        index: int,
        text: str,
        char_start: int,
        char_end: int,
        duration_ms: float,
        now_ms: float | None = None,
    ) -> PlaybackChunk:
        now = _now_ms() if now_ms is None else now_ms
        start = self.chunks[-1].end_ms if self.chunks else 0.0
        ch = PlaybackChunk(index, text, char_start, char_end, float(duration_ms), start, now)
        self.chunks.append(ch)
        if self.first_sent_at_ms is None:
            self.first_sent_at_ms = now
        return ch

    def mark_generation_done(self) -> None:
        self.generation_done = True

    def report_progress(
        self, played_ms: float, reply_id: int | None = None, now_ms: float | None = None
    ) -> None:
        if reply_id is not None and reply_id != self.reply_id:
            return
        self.client_played_ms = max(0.0, float(played_ms))
        self.client_report_at_ms = _now_ms() if now_ms is None else now_ms

    # ------------------------------------------------------------------ queries
    @property
    def total_duration_ms(self) -> float:
        return self.chunks[-1].end_ms if self.chunks else 0.0

    def estimated_played_ms(self, now_ms: float | None = None, prefer_client: bool = True) -> float:
        now = _now_ms() if now_ms is None else now_ms
        if self.first_sent_at_ms is None:
            return 0.0
        if prefer_client and self.client_played_ms is not None:
            # extrapolate from the last client report while audio keeps playing
            extra = 0.0 if self.client_report_at_ms is None else max(0.0, now - self.client_report_at_ms)
            played = self.client_played_ms + extra
        else:
            played = now - self.first_sent_at_ms - self.client_buffer_ms
        return float(min(max(0.0, played), self.total_duration_ms))

    def is_playing(self, now_ms: float | None = None) -> bool:
        """True while the driver may still be hearing this reply."""
        if not self.active or self.cancelled:
            return False
        if self.first_sent_at_ms is None:
            return True  # reply is being generated; interrupting it still counts
        now = _now_ms() if now_ms is None else now_ms
        if not self.generation_done:
            return True
        if self.client_played_ms is not None and self.client_report_at_ms is not None:
            if self.client_played_ms >= self.total_duration_ms - 20:
                return False
        est = now - self.first_sent_at_ms - self.client_buffer_ms
        return est < self.total_duration_ms + 150.0

    def split_at(self, played_ms: float) -> tuple[str, str, float]:
        """Return (heard_prefix, cut_off_suffix, heard_fraction) at ``played_ms``.

        Time inside a chunk is mapped linearly onto that chunk's characters and
        snapped back to a word boundary, so the prefix never ends mid-word.
        """
        text = self.full_text
        if not self.chunks or played_ms <= 0:
            return "", text, 0.0
        if played_ms >= self.total_duration_ms - 1e-6:
            return text, "", 1.0
        cut_char = 0
        for ch in self.chunks:
            if played_ms >= ch.end_ms:
                cut_char = ch.char_end
                continue
            if played_ms <= ch.start_ms:
                break
            frac = (played_ms - ch.start_ms) / max(ch.duration_ms, 1e-6)
            span = max(ch.char_end - ch.char_start, 0)
            pos = ch.char_start + int(frac * span)
            # snap back to word boundary unless we are exactly at one
            if (
                pos < len(text)
                and pos > ch.char_start
                and not text[pos].isspace()
                and not text[pos - 1].isspace()
            ):
                spaces = list(re.finditer(r"\s+", text[ch.char_start : pos]))
                m = spaces[-1] if spaces else None
                pos = ch.char_start + m.end() if m else ch.char_start
            cut_char = max(cut_char, pos)
            break
        cut_char = min(max(cut_char, 0), len(text))
        prefix = text[:cut_char].rstrip()
        suffix = text[len(prefix) :].lstrip() if prefix else text.lstrip()
        if prefix and suffix and not text[len(prefix) : len(prefix) + 1].isspace():
            suffix = text[len(prefix) :]
        frac = len(prefix) / max(len(text), 1)
        return prefix, suffix, frac

    def cancel(self) -> None:
        self.cancelled = True
        self.active = False

    def finish(self) -> None:
        self.active = False

    def state(self) -> dict:
        return {
            "reply_id": self.reply_id,
            "chunks": len(self.chunks),
            "total_duration_ms": round(self.total_duration_ms, 1),
            "generation_done": self.generation_done,
            "cancelled": self.cancelled,
            "active": self.active,
            "client_played_ms": self.client_played_ms,
        }

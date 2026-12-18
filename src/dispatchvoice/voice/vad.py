"""Streaming voice activity detection and turn-taking / endpointing.

* :class:`SileroOnnxVAD` runs the Silero VAD model directly through
  ``onnxruntime`` (no torch; torch mode is known to break on this box).
* :class:`EnergyVAD` is an adaptive energy fallback used when onnxruntime or the
  model file is unavailable.
* :class:`EndpointDetector` turns per-frame speech probabilities into turn
  events and decides end-of-turn from silence duration **plus** a partial
  transcript completeness heuristic, so a short road pause ("I'm at the dock,
  uh...") does not cut the driver off mid-sentence.
"""

from __future__ import annotations

import logging
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, Protocol

import numpy as np

from dispatchvoice.voice.audio import SAMPLE_RATE, pcm16_to_float, rms_dbfs

log = logging.getLogger(__name__)

FRAME_SAMPLES = 512  # 32 ms at 16 kHz
FRAME_MS = FRAME_SAMPLES / SAMPLE_RATE * 1000.0


class FrameVAD(Protocol):
    name: str

    def process(self, frame: np.ndarray) -> float:
        """Return speech probability in [0, 1] for one 512-sample float frame."""
        ...

    def reset(self) -> None: ...


def _find_silero_model() -> str | None:
    env = os.environ.get("DISPATCHVOICE_SILERO_ONNX")
    if env and Path(env).is_file():
        return env
    candidates: list[Path] = []
    try:
        import faster_whisper  # type: ignore

        candidates.append(Path(faster_whisper.__file__).parent / "assets" / "silero_vad_v6.onnx")
    except Exception:  # pragma: no cover
        pass
    try:
        import silero_vad  # type: ignore

        data = Path(silero_vad.__file__).parent / "data"
        # v5/v6 models (state input) first; older v4 exports (h/c inputs) are supported as a fallback
        candidates += [data / "silero_vad_16k_op15.onnx", data / "silero_vad.onnx"]
    except Exception:  # pragma: no cover - optional package
        pass
    for c in candidates:
        if c.is_file():
            return str(c)
    return None


class SileroOnnxVAD:
    """Silero VAD via onnxruntime. Expects exactly 512-sample frames at 16 kHz.

    Silero v5/v6 prepends a 64-sample context from the previous frame, so the
    model input is 576 samples. State is carried across frames.
    """

    name = "silero-onnx"
    CONTEXT = 64

    def __init__(self, model_path: str | None = None) -> None:
        import onnxruntime as ort

        path = model_path or _find_silero_model()
        if not path:
            raise FileNotFoundError("Silero ONNX model not found")
        opts = ort.SessionOptions()
        opts.inter_op_num_threads = 1
        opts.intra_op_num_threads = 1
        opts.log_severity_level = 3
        self.session = ort.InferenceSession(path, sess_options=opts, providers=["CPUExecutionProvider"])
        self.model_path = path
        self._inputs = {i.name for i in self.session.get_inputs()}
        if "input" in self._inputs and "state" in self._inputs:
            self._legacy = False
        elif {"input", "h", "c"} <= self._inputs:
            self._legacy = True  # export with separate h/c LSTM state (v4, or faster-whisper's v6 asset)
            shapes = {i.name: i.shape for i in self.session.get_inputs()}
            self._hc_dim = shapes["h"][2] if isinstance(shapes["h"][2], int) else 64
            self._hc_layers = shapes["h"][0] if isinstance(shapes["h"][0], int) else 2
            width = shapes["input"][1] if len(shapes["input"]) > 1 else None
            self._legacy_context = width == FRAME_SAMPLES + self.CONTEXT
        else:
            raise RuntimeError(f"unsupported Silero ONNX signature: {sorted(self._inputs)}")
        self.reset()

    def reset(self) -> None:
        self._state = np.zeros((2, 1, 128), dtype=np.float32)
        dims = (getattr(self, "_hc_layers", 2), 1, getattr(self, "_hc_dim", 64))
        self._h = np.zeros(dims, dtype=np.float32)
        self._c = np.zeros(dims, dtype=np.float32)
        self._context = np.zeros((1, self.CONTEXT), dtype=np.float32)

    def process(self, frame: np.ndarray) -> float:
        x = np.asarray(frame, dtype=np.float32).reshape(1, -1)
        if x.shape[1] != FRAME_SAMPLES:
            raise ValueError(f"expected {FRAME_SAMPLES} samples, got {x.shape[1]}")
        if self._legacy:
            xin = np.concatenate([self._context, x], axis=1) if self._legacy_context else x
            feed = {"input": xin, "h": self._h, "c": self._c}
            if "sr" in self._inputs:
                feed["sr"] = np.array(SAMPLE_RATE, dtype=np.int64)
            out, h, c = self.session.run(None, feed)
            self._h = np.asarray(h, dtype=np.float32)
            self._c = np.asarray(c, dtype=np.float32)
            if self._legacy_context:
                self._context = xin[:, -self.CONTEXT :]
            return float(np.asarray(out).reshape(-1)[0])
        inp = np.concatenate([self._context, x], axis=1)
        feed = {"input": inp, "state": self._state}
        if "sr" in self._inputs:
            feed["sr"] = np.array(SAMPLE_RATE, dtype=np.int64)
        out, state = self.session.run(None, feed)
        self._state = np.asarray(state, dtype=np.float32)
        self._context = inp[:, -self.CONTEXT :]
        return float(np.asarray(out).reshape(-1)[0])


class EnergyVAD:
    """Adaptive energy VAD fallback.

    Tracks a noise floor and reports speech when the frame is clearly above it
    and above an absolute floor. Probabilities are soft so downstream logic can
    use the same thresholds as Silero.
    """

    name = "energy"

    def __init__(self, margin_db: float = 9.0, abs_floor_db: float = -50.0) -> None:
        self.margin_db = margin_db
        self.abs_floor_db = abs_floor_db
        self.reset()

    def reset(self) -> None:
        self.noise_db = -60.0
        self._prev = 0.0

    def process(self, frame: np.ndarray) -> float:
        x = np.asarray(frame, dtype=np.float32)
        db = rms_dbfs(x)
        if db < self.noise_db:
            self.noise_db = 0.9 * self.noise_db + 0.1 * db
        else:
            self.noise_db = 0.995 * self.noise_db + 0.005 * db
        self.noise_db = max(self.noise_db, -90.0)
        snr = db - self.noise_db
        if db < self.abs_floor_db:
            p = 0.0
        else:
            p = float(1.0 / (1.0 + np.exp(-(snr - self.margin_db) / 2.0)))
        # light smoothing
        p = 0.6 * p + 0.4 * self._prev
        self._prev = p
        return p


def create_vad(prefer: str = "auto") -> FrameVAD:
    """Return Silero ONNX if available, otherwise the energy fallback."""
    if prefer in ("auto", "silero"):
        try:
            return SileroOnnxVAD()
        except Exception as exc:  # pragma: no cover - depends on environment
            if prefer == "silero":
                raise
            log.warning("Silero ONNX VAD unavailable (%s); using energy VAD", exc)
    return EnergyVAD()


# --------------------------------------------------------------------------- turn taking

Completeness = Literal["complete", "incomplete", "neutral"]

_TRAILING_INCOMPLETE = {
    "and",
    "or",
    "but",
    "so",
    "because",
    "cause",
    "if",
    "then",
    "uh",
    "um",
    "umm",
    "er",
    "erm",
    "hmm",
    "like",
    "the",
    "a",
    "an",
    "to",
    "of",
    "for",
    "with",
    "at",
    "on",
    "in",
    "my",
    "our",
    "is",
    "was",
    "will",
    "gonna",
    "going",
    "about",
    "around",
    "maybe",
    "probably",
    "that",
    "which",
    "when",
    "actually",
    "basically",
    "i'm",
    "im",
    "it's",
    "we're",
    "there's",
    "by",
    "from",
    "till",
    "until",
    "before",
    "after",
    "near",
}
_TRAILING_COMPLETE = {
    "thanks",
    "thank",
    "over",
    "done",
    "bye",
    "copy",
    "roger",
    "okay",
    "ok",
    "yes",
    "yeah",
    "yep",
    "no",
    "nope",
    "correct",
    "right",
    "sure",
    "please",
    "now",
}


def transcript_completeness(text: str | None) -> Completeness:
    """Heuristic: does a partial transcript look like a finished thought?"""
    if not text or not text.strip():
        return "neutral"
    t = text.strip()
    if t.endswith(("...", "…", ",", "-", "--")):
        return "incomplete"
    if t.endswith(("?", "!")):
        return "complete"
    words = re.findall(r"[\w']+", t.lower())
    if not words:
        return "neutral"
    last = words[-1]
    if last in _TRAILING_INCOMPLETE:
        return "incomplete"
    if last in _TRAILING_COMPLETE:
        return "complete"
    if len(words) <= 1:
        return "neutral"
    if t.endswith(".") and len(words) >= 3:
        return "complete"
    return "neutral"


@dataclass
class EndpointConfig:
    speech_threshold: float = 0.5
    neg_threshold: float = 0.35
    min_speech_ms: float = 160.0  # speech needed before a turn starts
    barge_in_speech_ms: float = 192.0  # sustained speech to count as barge-in
    end_silence_complete_ms: float = 450.0
    end_silence_neutral_ms: float = 700.0
    end_silence_incomplete_ms: float = 1300.0
    max_silence_ms: float = 2000.0  # hard cap regardless of transcript
    max_turn_ms: float = 30000.0
    min_utterance_ms: float = 250.0


@dataclass
class TurnEvent:
    kind: Literal["speech_start", "speech_end", "end_of_turn"]
    at_ms: float
    silence_ms: float = 0.0
    reason: str = ""


@dataclass
class EndpointDetector:
    """Streaming turn detector over fixed 32 ms frames."""

    config: EndpointConfig = field(default_factory=EndpointConfig)
    # state
    in_turn: bool = False
    speaking: bool = False
    clock_ms: float = 0.0
    turn_start_ms: float = 0.0
    speech_ms: float = 0.0
    silence_ms: float = 0.0
    speech_run_ms: float = 0.0
    partial_text: str = ""
    last_prob: float = 0.0
    frames_seen: int = 0

    def reset(self) -> None:
        self.in_turn = False
        self.speaking = False
        self.turn_start_ms = self.clock_ms
        self.speech_ms = 0.0
        self.silence_ms = 0.0
        self.speech_run_ms = 0.0
        self.partial_text = ""

    def reset_clock(self) -> None:
        self.clock_ms = 0.0
        self.frames_seen = 0
        self.reset()

    def set_partial(self, text: str) -> None:
        self.partial_text = text or ""

    @property
    def required_silence_ms(self) -> float:
        c = transcript_completeness(self.partial_text)
        cfg = self.config
        if c == "complete":
            return cfg.end_silence_complete_ms
        if c == "incomplete":
            return cfg.end_silence_incomplete_ms
        return cfg.end_silence_neutral_ms

    def process(self, prob: float) -> list[TurnEvent]:
        cfg = self.config
        self.clock_ms += FRAME_MS
        self.frames_seen += 1
        self.last_prob = prob
        events: list[TurnEvent] = []

        is_speech = prob >= cfg.speech_threshold if not self.speaking else prob >= cfg.neg_threshold
        if is_speech:
            self.speech_run_ms += FRAME_MS
            if self.in_turn:
                self.speech_ms += FRAME_MS
                self.silence_ms = 0.0
            if not self.speaking and self.speech_run_ms >= cfg.min_speech_ms:
                self.speaking = True
                if not self.in_turn:
                    self.in_turn = True
                    self.turn_start_ms = self.clock_ms - self.speech_run_ms
                    self.speech_ms = self.speech_run_ms
                    self.silence_ms = 0.0
                    self.partial_text = ""
                events.append(TurnEvent("speech_start", self.clock_ms))
        else:
            self.speech_run_ms = 0.0
            if self.speaking:
                self.speaking = False
                events.append(TurnEvent("speech_end", self.clock_ms))
            if self.in_turn:
                self.silence_ms += FRAME_MS

        if self.in_turn:
            turn_len = self.clock_ms - self.turn_start_ms
            need = self.required_silence_ms
            ended = False
            reason = ""
            if self.silence_ms >= need and self.silence_ms < cfg.max_silence_ms + FRAME_MS:
                ended, reason = True, f"silence>={need:.0f}ms ({transcript_completeness(self.partial_text)})"
            elif self.silence_ms >= cfg.max_silence_ms:
                ended, reason = True, "max_silence"
            elif turn_len >= cfg.max_turn_ms:
                ended, reason = True, "max_turn"
            if ended:
                events.append(TurnEvent("end_of_turn", self.clock_ms, self.silence_ms, reason))
                self.in_turn = False
                self.speaking = False
        return events


class FrameBuffer:
    """Re-chunk arbitrary PCM byte streams into fixed 512-sample frames."""

    def __init__(self, frame_samples: int = FRAME_SAMPLES) -> None:
        self.frame_bytes = frame_samples * 2
        self._buf = bytearray()

    def push(self, data: bytes) -> list[bytes]:
        self._buf.extend(data)
        out: list[bytes] = []
        while len(self._buf) >= self.frame_bytes:
            out.append(bytes(self._buf[: self.frame_bytes]))
            del self._buf[: self.frame_bytes]
        return out

    def flush(self) -> bytes | None:
        if not self._buf:
            return None
        rest = bytes(self._buf) + b"\x00" * (self.frame_bytes - len(self._buf))
        self._buf.clear()
        return rest

    def clear(self) -> None:
        self._buf.clear()


def frame_to_float(frame: bytes) -> np.ndarray:
    return pcm16_to_float(frame)

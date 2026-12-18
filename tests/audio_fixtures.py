"""Helpers to build driver audio for tests (edge-tts if online, else synthetic voiced noise)."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from dispatchvoice.voice.audio import SAMPLE_RATE, decode_to_pcm, duration_ms, float_to_pcm16, silence

CACHE = Path("/tmp/dv_test_audio")


def synth_voice_like(seconds: float = 2.0, seed: int = 0) -> bytes:
    rng = np.random.default_rng(seed)
    t = np.arange(int(SAMPLE_RATE * seconds)) / SAMPLE_RATE
    f0 = 120 + 10 * np.sin(2 * np.pi * 0.7 * t)
    sig = sum(a * np.sin(2 * np.pi * f0 * k * t) for k, a in ((1, 0.5), (2, 0.3), (3, 0.15)))
    env = 0.6 + 0.4 * np.sin(2 * np.pi * 3.5 * t) ** 2
    sig = 0.3 * sig * env + 0.005 * rng.standard_normal(len(t))
    return float_to_pcm16(sig.astype(np.float32))


def driver_speech(
    text: str = "Hi, this is Ravi. My ETA is now 4:30 PM.", voice: str = "en-US-GuyNeural"
) -> bytes:
    CACHE.mkdir(exist_ok=True)
    key = CACHE / (str(abs(hash((text, voice)))) + ".pcm")
    if key.exists():
        return key.read_bytes()
    try:
        import subprocess
        import sys
        import tempfile

        with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as tf:
            out = tf.name
        exe = str(Path(sys.executable).parent / "edge-tts")
        subprocess.run(
            [exe, "--voice", voice, "--text", text, "--write-media", out],
            check=True,
            timeout=30,
            capture_output=True,
        )
        pcm = decode_to_pcm(Path(out).read_bytes())
        if duration_ms(pcm) < 500:
            raise RuntimeError("too short")
    except Exception:
        pcm = synth_voice_like(3.0)
    key.write_bytes(pcm)
    return pcm


def road_noise(ms: float, level: float = 0.002, seed: int = 1) -> bytes:
    rng = np.random.default_rng(seed)
    return float_to_pcm16((level * rng.standard_normal(int(SAMPLE_RATE * ms / 1000))).astype(np.float32))


def utterance_stream(pcm: bytes, lead_ms: float = 300, tail_ms: float = 1600) -> bytes:
    return road_noise(lead_ms) + pcm + road_noise(tail_ms)


def frames_of(pcm: bytes, chunk: int = 1024):
    for i in range(0, len(pcm), chunk):
        yield pcm[i : i + chunk]


__all__ = ["driver_speech", "road_noise", "utterance_stream", "frames_of", "silence", "synth_voice_like"]

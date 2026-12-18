"""PCM / WAV / compressed-audio helpers.

PyAV is broken on some boxes, so compressed audio (MP3 from edge-tts) is decoded
with an ``ffmpeg`` subprocess and WAV files are read with the stdlib ``wave``
module. Everything inside the pipeline is 16-bit mono PCM at 16 kHz.
"""

from __future__ import annotations

import io
import shutil
import subprocess
import wave

import numpy as np

SAMPLE_RATE = 16000
BYTES_PER_SAMPLE = 2


def pcm16_to_float(pcm: bytes | np.ndarray) -> np.ndarray:
    """int16 PCM bytes (or array) -> float32 in [-1, 1]."""
    if isinstance(pcm, np.ndarray):
        arr = pcm.astype(np.int16, copy=False)
    else:
        if len(pcm) % 2:
            pcm = pcm[:-1]
        arr = np.frombuffer(pcm, dtype="<i2")
    return (arr.astype(np.float32) / 32768.0).copy()


def float_to_pcm16(audio: np.ndarray) -> bytes:
    """float32 in [-1, 1] -> int16 little-endian PCM bytes."""
    clipped = np.clip(np.asarray(audio, dtype=np.float32), -1.0, 1.0)
    return (clipped * 32767.0).astype("<i2").tobytes()


def duration_ms(pcm: bytes, sample_rate: int = SAMPLE_RATE) -> float:
    return len(pcm) / BYTES_PER_SAMPLE / sample_rate * 1000.0


def pcm16_to_wav(pcm: bytes, sample_rate: int = SAMPLE_RATE) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm)
    return buf.getvalue()


def wav_to_pcm16(data: bytes) -> tuple[bytes, int]:
    with wave.open(io.BytesIO(data), "rb") as wf:
        channels = wf.getnchannels()
        width = wf.getsampwidth()
        rate = wf.getframerate()
        frames = wf.readframes(wf.getnframes())
    if width != 2:
        raise ValueError(f"only 16-bit WAV supported, got {width * 8}-bit")
    if channels > 1:
        arr = np.frombuffer(frames, dtype="<i2").reshape(-1, channels)
        frames = arr.mean(axis=1).astype("<i2").tobytes()
    return frames, rate


def resample_pcm16(pcm: bytes, src_rate: int, dst_rate: int = SAMPLE_RATE) -> bytes:
    """Linear-interpolation resampler (good enough for speech)."""
    if src_rate == dst_rate or not pcm:
        return pcm
    x = pcm16_to_float(pcm)
    n_out = int(round(len(x) * dst_rate / src_rate))
    if n_out <= 0:
        return b""
    src_idx = np.arange(n_out, dtype=np.float64) * (src_rate / dst_rate)
    y = np.interp(src_idx, np.arange(len(x)), x).astype(np.float32)
    return float_to_pcm16(y)


def decode_to_pcm(data: bytes, sample_rate: int = SAMPLE_RATE, timeout: float = 30.0) -> bytes:
    """Decode WAV/MP3/OGG/WebM bytes to 16-bit mono PCM at ``sample_rate``.

    WAV is handled natively; anything else goes through ``ffmpeg``.
    """
    if data[:4] == b"RIFF" and data[8:12] == b"WAVE":
        pcm, rate = wav_to_pcm16(data)
        return resample_pcm16(pcm, rate, sample_rate)
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("ffmpeg is required to decode compressed audio")
    proc = subprocess.run(
        [
            ffmpeg,
            "-nostdin",
            "-loglevel",
            "error",
            "-i",
            "pipe:0",
            "-f",
            "s16le",
            "-acodec",
            "pcm_s16le",
            "-ac",
            "1",
            "-ar",
            str(sample_rate),
            "pipe:1",
        ],
        input=data,
        capture_output=True,
        timeout=timeout,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg decode failed: {proc.stderr.decode(errors='replace')[:300]}")
    return proc.stdout


def rms_dbfs(audio: np.ndarray) -> float:
    if audio.size == 0:
        return -120.0
    rms = float(np.sqrt(np.mean(np.square(audio, dtype=np.float64))))
    return 20.0 * np.log10(max(rms, 1e-6))


def silence(ms: float, sample_rate: int = SAMPLE_RATE) -> bytes:
    return b"\x00\x00" * int(sample_rate * ms / 1000.0)

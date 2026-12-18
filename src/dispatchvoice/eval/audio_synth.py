"""Noisy-road audio fixture generator for the DispatchVoice eval suite.

Generates realistic 16 kHz mono PCM16 WAV driver utterances:

1. Speech: ``edge-tts`` neural voices (several US/Indian English voices so the
   simulated callers sound different). If edge-tts is unavailable or offline,
   falls back to ffmpeg's built-in ``flite`` voices, and finally to a
   deterministic formant-like "pseudo speech" signal so CI never depends on
   the network.
2. Noise: synthesized truck-cab / highway / dock backgrounds built from
   brown + pink noise, engine harmonics and (for docks) impulsive clanks.
3. Mixing at a configurable SNR (e.g. 15 dB highway cab, 10 dB dock), with
   the SNR measured on active speech frames.
4. Optional road colouring of the speech itself (cab mic bandwidth + light
   compression) and barge-in timing: the driver starts talking N ms into the
   agent's TTS playback.

Only ``numpy`` and the ``ffmpeg`` binary are required.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import shutil
import subprocess
import tempfile
import wave
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Literal

import numpy as np

SAMPLE_RATE = 16_000
NoiseKind = Literal["highway", "cab_idle", "dock", "none"]

# A few distinct neural voices for simulated drivers; the agent uses a separate voice.
DRIVER_VOICES = [
    "en-US-GuyNeural",
    "en-US-ChristopherNeural",
    "en-US-EricNeural",
    "en-US-RogerNeural",
    "en-US-SteffanNeural",
    "en-IN-PrabhatNeural",
]
AGENT_VOICE = "en-US-AriaNeural"

NOISE_PRESETS: dict[str, float] = {
    # preset name -> default SNR in dB
    "highway": 15.0,
    "cab_idle": 20.0,
    "dock": 10.0,
}


@dataclass
class AudioClip:
    path: str
    text: str
    sample_rate: int
    channels: int
    duration_s: float
    tts_backend: str
    voice: str
    noise: str
    snr_db: float | None
    measured_snr_db: float | None
    sha256: str
    speech_start_s: float = 0.0
    speech_end_s: float = 0.0

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class BargeInFixture:
    """Driver interrupts the agent ``barge_in_at_ms`` into agent playback."""

    path: str  # mixed timeline: agent playback + driver overlap
    agent_path: str
    driver_path: str
    barge_in_at_ms: int
    barge_in_sample: int
    agent_duration_ms: int
    driver_onset_ms: int  # detected by energy VAD on the mixed timeline
    sample_rate: int = SAMPLE_RATE
    markers: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


# --------------------------------------------------------------------------- WAV IO
def write_wav(path: str | Path, samples: np.ndarray, sample_rate: int = SAMPLE_RATE) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    x = np.clip(np.asarray(samples, dtype=np.float64), -1.0, 1.0)
    pcm = (x * 32767.0).astype("<i2")
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sample_rate)
        w.writeframes(pcm.tobytes())


def read_wav(path: str | Path) -> tuple[np.ndarray, int]:
    with wave.open(str(path), "rb") as w:
        ch = w.getnchannels()
        sr = w.getframerate()
        sw = w.getsampwidth()
        raw = w.readframes(w.getnframes())
    if sw != 2:
        raise ValueError(f"{path}: expected 16-bit PCM, got {sw * 8}-bit")
    x = np.frombuffer(raw, dtype="<i2").astype(np.float64) / 32768.0
    if ch > 1:
        x = x.reshape(-1, ch).mean(axis=1)
    return x, sr


def wav_info(path: str | Path) -> dict:
    with wave.open(str(path), "rb") as w:
        return {
            "channels": w.getnchannels(),
            "sample_rate": w.getframerate(),
            "sample_width_bits": w.getsampwidth() * 8,
            "frames": w.getnframes(),
            "duration_s": round(w.getnframes() / float(w.getframerate()), 3),
        }


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def have_ffmpeg() -> bool:
    return shutil.which("ffmpeg") is not None


def _ffmpeg(args: list[str]) -> None:
    subprocess.run(
        ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", *args],
        check=True,
        capture_output=True,
        timeout=120,
    )


def _decode_to_16k(src: Path, dst: Path) -> None:
    _ffmpeg(["-i", str(src), "-ac", "1", "-ar", str(SAMPLE_RATE), "-sample_fmt", "s16", str(dst)])


# --------------------------------------------------------------------------- speech
def _edge_tts(text: str, voice: str, out_mp3: Path, timeout_s: float = 25.0) -> bool:
    try:
        import edge_tts  # type: ignore
    except Exception:
        return False

    async def _run() -> None:
        communicate = edge_tts.Communicate(text, voice)
        await asyncio.wait_for(communicate.save(str(out_mp3)), timeout=timeout_s)

    try:
        try:
            asyncio.get_running_loop()
            in_loop = True
        except RuntimeError:
            in_loop = False
        if in_loop:
            # called from async code (the eval runner): run in a separate thread
            import concurrent.futures

            with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
                pool.submit(asyncio.run, _run()).result(timeout=timeout_s + 10)
        else:
            asyncio.run(_run())
        return out_mp3.exists() and out_mp3.stat().st_size > 0
    except Exception:
        return False


def _flite(text: str, out_wav: Path, voice: str = "slt") -> bool:
    if not have_ffmpeg():
        return False
    safe = "".join(c if c.isalnum() or c in " .,?-" else " " for c in text).replace("'", "")
    try:
        _ffmpeg(
            [
                "-f", "lavfi",
                "-i", f"flite=text='{safe}':voice={voice}",
                "-ac", "1", "-ar", str(SAMPLE_RATE), "-sample_fmt", "s16", str(out_wav),
            ]
        )
        return out_wav.exists() and out_wav.stat().st_size > 44
    except Exception:
        return False


def _pseudo_speech(text: str, seed: int) -> np.ndarray:
    """Deterministic voiced-sounding placeholder used only when no TTS exists.

    It is not intelligible; it exists so timing, VAD and SNR code paths can be
    exercised offline. Duration scales with the text length.
    """
    rng = np.random.default_rng(seed)
    words = max(1, len(text.split()))
    dur = 0.32 * words + 0.3
    n = int(dur * SAMPLE_RATE)
    t = np.arange(n) / SAMPLE_RATE
    f0 = 110 + 20 * np.sin(2 * np.pi * 0.7 * t)
    phase = 2 * np.pi * np.cumsum(f0) / SAMPLE_RATE
    sig = sum(np.sin(k * phase) / k for k in range(1, 12))
    env = 0.55 + 0.45 * np.sin(2 * np.pi * 4.0 * t + rng.uniform(0, 6.28))
    sig = sig * env
    sig[: int(0.05 * SAMPLE_RATE)] = 0
    return 0.3 * sig / (np.max(np.abs(sig)) + 1e-9)


def _trim_silence(x: np.ndarray, thresh_db: float = -45.0, pad_s: float = 0.08) -> np.ndarray:
    if x.size == 0:
        return x
    frame = int(0.02 * SAMPLE_RATE)
    n = len(x) // frame
    if n == 0:
        return x
    rms = np.sqrt(np.mean(x[: n * frame].reshape(n, frame) ** 2, axis=1) + 1e-12)
    db = 20 * np.log10(rms / (rms.max() + 1e-12))
    active = np.where(db > thresh_db)[0]
    if active.size == 0:
        return x
    pad = int(pad_s * SAMPLE_RATE)
    start = max(0, active[0] * frame - pad)
    end = min(len(x), (active[-1] + 1) * frame + pad)
    return x[start:end]


def synthesize_speech(
    text: str,
    out_wav: str | Path,
    *,
    voice: str = DRIVER_VOICES[0],
    backend: Literal["auto", "edge", "flite", "pseudo"] = "auto",
    lead_silence_s: float = 0.25,
    tail_silence_s: float = 0.35,
) -> tuple[np.ndarray, str]:
    """Synthesize ``text`` to a clean 16 kHz mono WAV. Returns (samples, backend_used)."""
    out_wav = Path(out_wav)
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    seed = int(hashlib.sha256(text.encode()).hexdigest()[:8], 16)
    speech: np.ndarray | None = None
    used = "pseudo"
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        if backend in ("auto", "edge"):
            mp3 = tmp / "tts.mp3"
            if _edge_tts(text, voice, mp3):
                wav = tmp / "tts.wav"
                try:
                    _decode_to_16k(mp3, wav)
                    speech, _ = read_wav(wav)
                    used = "edge-tts"
                except Exception:
                    speech = None
            if speech is None and backend == "edge":
                raise RuntimeError("edge-tts synthesis failed")
        if speech is None and backend in ("auto", "flite"):
            wav = tmp / "flite.wav"
            if _flite(text, wav):
                speech, _ = read_wav(wav)
                used = "flite"
        if speech is None:
            speech = _pseudo_speech(text, seed)
            used = "pseudo"
    speech = _trim_silence(speech)
    peak = np.max(np.abs(speech)) + 1e-9
    speech = speech / peak * 0.7
    clip = np.concatenate(
        [np.zeros(int(lead_silence_s * SAMPLE_RATE)), speech, np.zeros(int(tail_silence_s * SAMPLE_RATE))]
    )
    write_wav(out_wav, clip)
    return clip, used


# --------------------------------------------------------------------------- noise
def _spectral_noise(n: int, exponent: float, rng: np.random.Generator) -> np.ndarray:
    """Noise with power spectrum ~ 1/f**exponent (1 = pink, 2 = brown)."""
    white = rng.standard_normal(n)
    spec = np.fft.rfft(white)
    freqs = np.fft.rfftfreq(n, 1 / SAMPLE_RATE)
    scale = np.ones_like(freqs)
    scale[1:] = 1.0 / np.power(freqs[1:], exponent / 2)
    out = np.fft.irfft(spec * scale, n)
    return out / (np.std(out) + 1e-9)


def _bandlimit(x: np.ndarray, lo: float | None, hi: float | None) -> np.ndarray:
    spec = np.fft.rfft(x)
    f = np.fft.rfftfreq(len(x), 1 / SAMPLE_RATE)
    mask = np.ones_like(f)
    if lo:
        mask *= 1.0 / (1.0 + (lo / np.maximum(f, 1e-3)) ** 4)
    if hi:
        mask *= 1.0 / (1.0 + (f / hi) ** 4)
    return np.fft.irfft(spec * mask, len(x))


def synthesize_noise(kind: NoiseKind, duration_s: float, seed: int = 0) -> np.ndarray:
    """Synthesize a truck-cab / highway / dock background of ``duration_s`` seconds."""
    n = max(1, int(duration_s * SAMPLE_RATE))
    if kind == "none":
        return np.zeros(n)
    rng = np.random.default_rng(seed)
    t = np.arange(n) / SAMPLE_RATE
    road = _spectral_noise(n, 1.0, rng)  # tyre / wind hiss: pink
    rumble = _bandlimit(_spectral_noise(n, 2.0, rng), None, 180.0)  # road rumble: brown, low
    if kind == "highway":
        engine_f = 38.0 + rng.uniform(-3, 3)  # diesel firing fundamental at highway RPM
        engine = sum(a * np.sin(2 * np.pi * engine_f * k * t + rng.uniform(0, 6.28)) for k, a in
                     [(1, 1.0), (2, 0.6), (3, 0.35), (4, 0.2)])
        wind = _bandlimit(road, 300.0, 3000.0) * (0.8 + 0.2 * np.sin(2 * np.pi * 0.15 * t))
        bumps = 1.0 + 0.25 * np.abs(_bandlimit(rng.standard_normal(n), None, 3.0))
        noise = 0.9 * rumble + 0.55 * engine + 0.8 * wind * bumps
    elif kind == "cab_idle":
        engine_f = 22.0
        engine = sum(a * np.sin(2 * np.pi * engine_f * k * t) for k, a in [(1, 1.0), (2, 0.7), (4, 0.3)])
        noise = 0.6 * rumble + 0.9 * engine + 0.25 * _bandlimit(road, 200.0, 2000.0)
    elif kind == "dock":
        noise = 0.5 * _bandlimit(road, 100.0, 5000.0) + 0.5 * rumble
        for _ in range(max(1, int(duration_s / 1.5))):
            start = int(rng.integers(0, max(1, n - int(0.3 * SAMPLE_RATE))))
            ln = int(0.22 * SAMPLE_RATE)
            seg = np.sin(2 * np.pi * 1050 * np.arange(ln) / SAMPLE_RATE) * np.hanning(ln)
            noise[start : start + ln] += 0.9 * seg[: n - start]
        for _ in range(max(1, int(duration_s))):
            start = int(rng.integers(0, n))
            ln = min(int(0.08 * SAMPLE_RATE), n - start)
            if ln > 4:
                clank = rng.standard_normal(ln) * np.exp(-np.arange(ln) / (0.015 * SAMPLE_RATE))
                noise[start : start + ln] += 1.2 * _bandlimit(clank, 800.0, None)[:ln]
    else:
        raise ValueError(f"unknown noise kind {kind!r}")
    return noise / (np.std(noise) + 1e-9)


def _active_rms(x: np.ndarray) -> float:
    frame = int(0.02 * SAMPLE_RATE)
    n = len(x) // frame
    if n == 0:
        return float(np.sqrt(np.mean(x**2) + 1e-12))
    rms = np.sqrt(np.mean(x[: n * frame].reshape(n, frame) ** 2, axis=1) + 1e-12)
    active = rms[rms > 0.1 * rms.max()]
    return float(np.sqrt(np.mean(active**2))) if active.size else float(np.sqrt(np.mean(rms**2)))


def measure_snr_db(clean: np.ndarray, noisy: np.ndarray) -> float:
    m = min(len(clean), len(noisy))
    noise = noisy[:m] - clean[:m]
    return float(20 * np.log10((_active_rms(clean[:m]) + 1e-12) / (np.sqrt(np.mean(noise**2)) + 1e-12)))


def mix_at_snr(speech: np.ndarray, noise: np.ndarray, snr_db: float) -> np.ndarray:
    if len(noise) < len(speech):
        noise = np.tile(noise, int(np.ceil(len(speech) / max(1, len(noise)))))
    noise = noise[: len(speech)]
    s_rms = _active_rms(speech)
    n_rms = np.sqrt(np.mean(noise**2)) + 1e-12
    target_n = s_rms / (10 ** (snr_db / 20))
    mixed = speech + noise * (target_n / n_rms)
    peak = np.max(np.abs(mixed))
    if peak > 0.98:
        mixed = mixed / peak * 0.98
    return mixed


def colour_for_cab_mic(speech: np.ndarray) -> np.ndarray:
    """Cheap cab-mic colouring: band-limit 200 Hz-3.8 kHz and lightly compress."""
    y = _bandlimit(speech, 200.0, 3800.0)
    y = np.tanh(1.6 * y) / np.tanh(1.6)
    return y / (np.max(np.abs(y)) + 1e-9) * (np.max(np.abs(speech)) + 1e-9)


# --------------------------------------------------------------------------- fixtures
def make_driver_clip(
    text: str,
    out_wav: str | Path,
    *,
    noise: NoiseKind = "highway",
    snr_db: float | None = None,
    voice: str | None = None,
    driver_index: int = 0,
    backend: Literal["auto", "edge", "flite", "pseudo"] = "auto",
    cab_mic: bool = True,
    seed: int | None = None,
) -> AudioClip:
    """Generate one driver utterance WAV, optionally mixed with road noise."""
    out_wav = Path(out_wav)
    voice = voice or DRIVER_VOICES[driver_index % len(DRIVER_VOICES)]
    clean_path = out_wav.with_suffix(".clean.wav")
    speech, used = synthesize_speech(text, clean_path, voice=voice, backend=backend)
    if noise != "none" and cab_mic:
        speech = colour_for_cab_mic(speech)
    if noise == "none":
        final = speech
        snr = None
        measured = None
    else:
        snr = NOISE_PRESETS.get(noise, 15.0) if snr_db is None else snr_db
        if seed is None:
            seed = int(hashlib.sha256((text + noise).encode()).hexdigest()[:8], 16)
        bg = synthesize_noise(noise, len(speech) / SAMPLE_RATE + 0.1, seed=seed)
        final = mix_at_snr(speech, bg, snr)
        measured = round(measure_snr_db(speech, final), 2)
    write_wav(out_wav, final)
    clean_path.unlink(missing_ok=True)
    info = wav_info(out_wav)
    return AudioClip(
        path=str(out_wav),
        text=text,
        sample_rate=info["sample_rate"],
        channels=info["channels"],
        duration_s=info["duration_s"],
        tts_backend=used,
        voice=voice,
        noise=noise,
        snr_db=snr,
        measured_snr_db=measured,
        sha256=_sha256(out_wav),
        speech_start_s=0.25,
        speech_end_s=round(info["duration_s"] - 0.35, 3),
    )


def energy_vad_onset_ms(x: np.ndarray, *, frame_ms: int = 20, rel_db: float = 9.0) -> int | None:
    """Very small energy VAD used for barge-in marker checks (not the production VAD)."""
    frame = int(SAMPLE_RATE * frame_ms / 1000)
    n = len(x) // frame
    if n < 3:
        return None
    rms = np.sqrt(np.mean(x[: n * frame].reshape(n, frame) ** 2, axis=1) + 1e-12)
    db = 20 * np.log10(rms)
    floor = np.percentile(db, 20)
    hot = db > floor + rel_db
    for i in range(len(hot) - 2):
        if hot[i] and hot[i + 1] and hot[i + 2]:
            return i * frame_ms
    return None


def make_barge_in_fixture(
    agent_text: str,
    driver_text: str,
    out_dir: str | Path,
    *,
    barge_in_at_ms: int = 800,
    noise: NoiseKind = "highway",
    snr_db: float | None = None,
    driver_index: int = 0,
    backend: Literal["auto", "edge", "flite", "pseudo"] = "auto",
    stem: str = "bargein",
) -> BargeInFixture:
    """Build a timeline where the driver starts talking ``barge_in_at_ms`` into agent playback.

    Writes ``<stem>_agent.wav`` (agent TTS), ``<stem>_driver.wav`` (noisy driver audio)
    and ``<stem>_mixed.wav`` (what the cab microphone hears), plus a JSON marker file.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    agent_path = out_dir / f"{stem}_agent.wav"
    driver_path = out_dir / f"{stem}_driver.wav"
    mixed_path = out_dir / f"{stem}_mixed.wav"
    agent, _ = synthesize_speech(agent_text, agent_path, voice=AGENT_VOICE, backend=backend, lead_silence_s=0.05)
    driver_clip = make_driver_clip(
        driver_text, driver_path, noise=noise, snr_db=snr_db, driver_index=driver_index, backend=backend
    )
    driver, _ = read_wav(driver_path)
    # the driver's clip has 0.25 s lead silence; align the driver's speech onset to barge_in_at_ms
    offset = int(barge_in_at_ms * SAMPLE_RATE / 1000) - int(driver_clip.speech_start_s * SAMPLE_RATE)
    offset = max(0, offset)
    total = max(len(agent), offset + len(driver))
    mixed = np.zeros(total)
    mixed[: len(agent)] += 0.8 * agent
    mixed[offset : offset + len(driver)] += driver
    peak = np.max(np.abs(mixed))
    if peak > 0.98:
        mixed *= 0.98 / peak
    write_wav(mixed_path, mixed)
    # detect the onset on the driver track alone: on the mixed track the agent's
    # own playback would trigger the energy VAD before the driver starts.
    driver_onset = energy_vad_onset_ms(driver)
    onset_ms = int(offset * 1000 / SAMPLE_RATE + (driver_onset or 0))
    fx = BargeInFixture(
        path=str(mixed_path),
        agent_path=str(agent_path),
        driver_path=str(driver_path),
        barge_in_at_ms=barge_in_at_ms,
        barge_in_sample=int(barge_in_at_ms * SAMPLE_RATE / 1000),
        agent_duration_ms=int(len(agent) * 1000 / SAMPLE_RATE),
        driver_onset_ms=onset_ms,
    )
    fx.markers = {
        "type": "barge_in",
        "barge_in_at_ms": barge_in_at_ms,
        "barge_in_sample": fx.barge_in_sample,
        "agent_duration_ms": fx.agent_duration_ms,
        "driver_onset_detected_ms": onset_ms,
        "agent_text": agent_text,
        "driver_text": driver_text,
        "sample_rate": SAMPLE_RATE,
    }
    (out_dir / f"{stem}_markers.json").write_text(json.dumps(fx.markers, indent=2))
    return fx


def main(argv: list[str] | None = None) -> int:
    import argparse

    p = argparse.ArgumentParser(description="Generate noisy-road driver audio fixtures")
    p.add_argument("text")
    p.add_argument("-o", "--out", default="driver.wav")
    p.add_argument("--noise", default="highway", choices=["highway", "cab_idle", "dock", "none"])
    p.add_argument("--snr", type=float, default=None)
    p.add_argument("--backend", default="auto", choices=["auto", "edge", "flite", "pseudo"])
    p.add_argument("--driver-index", type=int, default=0)
    a = p.parse_args(argv)
    clip = make_driver_clip(
        a.text, a.out, noise=a.noise, snr_db=a.snr, backend=a.backend, driver_index=a.driver_index
    )
    print(json.dumps(clip.to_dict(), indent=2))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())

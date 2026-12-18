"""Streaming voice pipeline: VAD, STT, TTS, barge-in and call orchestration."""

from dispatchvoice.voice.audio import (
    SAMPLE_RATE,
    decode_to_pcm,
    duration_ms,
    float_to_pcm16,
    pcm16_to_float,
    pcm16_to_wav,
)
from dispatchvoice.voice.barge_in import BargeInEvent, PlaybackChunk, PlaybackTracker
from dispatchvoice.voice.pipeline import CallLatency, PipelineConfig, VoiceCallPipeline
from dispatchvoice.voice.session import SessionProtocol, StubDispatchSession
from dispatchvoice.voice.stt import (
    FasterWhisperSTT,
    GroqWhisperSTT,
    MockSTT,
    STTBackend,
    Transcript,
    create_stt,
)
from dispatchvoice.voice.tts import (
    EdgeTTSBackend,
    LocalFallbackTTS,
    TTSBackend,
    TTSChunk,
    create_tts,
    split_sentences,
)
from dispatchvoice.voice.vad import (
    FRAME_SAMPLES,
    EndpointConfig,
    EndpointDetector,
    EnergyVAD,
    FrameVAD,
    SileroOnnxVAD,
    TurnEvent,
    create_vad,
    transcript_completeness,
)

__all__ = [
    "SAMPLE_RATE",
    "decode_to_pcm",
    "pcm16_to_float",
    "float_to_pcm16",
    "pcm16_to_wav",
    "duration_ms",
    "FRAME_SAMPLES",
    "SileroOnnxVAD",
    "EnergyVAD",
    "FrameVAD",
    "EndpointDetector",
    "EndpointConfig",
    "TurnEvent",
    "create_vad",
    "transcript_completeness",
    "STTBackend",
    "Transcript",
    "FasterWhisperSTT",
    "GroqWhisperSTT",
    "MockSTT",
    "create_stt",
    "TTSBackend",
    "TTSChunk",
    "EdgeTTSBackend",
    "LocalFallbackTTS",
    "create_tts",
    "split_sentences",
    "BargeInEvent",
    "PlaybackChunk",
    "PlaybackTracker",
    "SessionProtocol",
    "StubDispatchSession",
    "CallLatency",
    "PipelineConfig",
    "VoiceCallPipeline",
]

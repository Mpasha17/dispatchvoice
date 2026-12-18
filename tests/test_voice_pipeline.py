import asyncio

import numpy as np
import pytest
from audio_fixtures import driver_speech, frames_of, road_noise, synth_voice_like, utterance_stream

from dispatchvoice.voice.audio import decode_to_pcm, duration_ms, float_to_pcm16, pcm16_to_float, pcm16_to_wav
from dispatchvoice.voice.pipeline import PipelineConfig, VoiceCallPipeline
from dispatchvoice.voice.session import SessionProtocol, StubDispatchSession
from dispatchvoice.voice.stt import MockSTT, clean_transcript
from dispatchvoice.voice.tts import EdgeTTSBackend, LocalFallbackTTS, split_sentences
from dispatchvoice.voice.vad import (
    FRAME_SAMPLES,
    EndpointConfig,
    EndpointDetector,
    EnergyVAD,
    FrameBuffer,
    SileroOnnxVAD,
    create_vad,
    frame_to_float,
    transcript_completeness,
)


# ------------------------------------------------------------------ audio utils
def test_pcm_roundtrip_and_wav():
    x = np.sin(np.linspace(0, 20, 1600)).astype(np.float32) * 0.5
    pcm = float_to_pcm16(x)
    assert len(pcm) == 3200
    assert np.max(np.abs(pcm16_to_float(pcm) - x)) < 1e-3
    wav = pcm16_to_wav(pcm)
    assert decode_to_pcm(wav) == pcm
    assert abs(duration_ms(pcm) - 100) < 1e-6


def test_frame_buffer_rechunks_arbitrary_sizes():
    fb = FrameBuffer()
    data = b"\x01\x00" * (FRAME_SAMPLES * 3 + 100)
    out = []
    for i in range(0, len(data), 333):
        out += fb.push(data[i : i + 333])
    assert len(out) == 3 and all(len(f) == FRAME_SAMPLES * 2 for f in out)
    rest = fb.flush()
    assert rest is not None and len(rest) == FRAME_SAMPLES * 2


# ------------------------------------------------------------------ VAD
def _probs(vad, pcm):
    fb = FrameBuffer()
    return [vad.process(frame_to_float(f)) for f in fb.push(pcm)]


def test_silero_onnx_detects_speech_and_silence():
    vad = SileroOnnxVAD()
    speech = driver_speech()
    ps = np.array(_probs(vad, speech))
    vad.reset()
    pn = np.array(_probs(vad, road_noise(2000)))
    assert ps.max() > 0.8
    assert (ps > 0.5).mean() > 0.4
    assert (pn > 0.5).mean() < 0.05


def test_energy_fallback_detects_speech():
    vad = EnergyVAD()
    ps = np.array(_probs(vad, synth_voice_like(2.0)))
    pn = np.array(_probs(vad, road_noise(1500)))
    assert (ps > 0.5).mean() > 0.5
    assert (pn > 0.5).mean() < 0.1


def test_create_vad_returns_working_vad():
    v = create_vad()
    assert v.name in ("silero-onnx", "energy")
    assert 0.0 <= v.process(np.zeros(FRAME_SAMPLES, dtype=np.float32)) <= 1.0
    e = create_vad("energy")
    assert e.name == "energy"


# ------------------------------------------------------------------ endpointing
def feed(det, probs):
    evs = []
    for p in probs:
        evs += det.process(p)
    return evs


def test_completeness_heuristic():
    assert transcript_completeness("I'm at the dock and") == "incomplete"
    assert transcript_completeness("my ETA is uh") == "incomplete"
    assert transcript_completeness("I'll be there by,") == "incomplete"
    assert transcript_completeness("Which gate do I use?") == "complete"
    assert transcript_completeness("yes") == "complete"
    assert transcript_completeness("I will reach around four thirty") == "neutral"
    assert transcript_completeness("") == "neutral"


def test_endpoint_pause_mid_sentence_does_not_end_turn():
    det = EndpointDetector(EndpointConfig())
    feed(det, [0.9] * 30)  # ~1 s speech
    det.set_partial("I'm stuck at the dock and")  # incomplete -> wait longer
    evs = feed(det, [0.05] * 28)  # ~900 ms pause
    assert not any(e.kind == "end_of_turn" for e in evs)
    assert det.in_turn
    feed(det, [0.9] * 20)  # driver continues
    det.set_partial("I'm stuck at the dock and my ETA is now 5 PM")
    evs = feed(det, [0.05] * 25)  # ~800 ms
    ends = [e for e in evs if e.kind == "end_of_turn"]
    assert len(ends) == 1
    assert 650 <= ends[0].silence_ms <= 800


def test_endpoint_complete_sentence_ends_faster():
    det = EndpointDetector(EndpointConfig())
    feed(det, [0.9] * 30)
    det.set_partial("Which gate do I check in at?")
    evs = feed(det, [0.05] * 16)  # ~512 ms
    ends = [e for e in evs if e.kind == "end_of_turn"]
    assert len(ends) == 1 and ends[0].silence_ms < 560


def test_endpoint_short_click_ignored():
    det = EndpointDetector(EndpointConfig())
    evs = feed(det, [0.9] * 2 + [0.0] * 60)  # 64 ms blip
    assert evs == [] and not det.in_turn


# ------------------------------------------------------------------ STT / TTS
def test_clean_transcript_collapses_loops():
    assert clean_transcript("High rowdy. High rowdy. High rowdy. ok") == "High rowdy. ok"
    assert clean_transcript("this is dispatch, this is dispatch, this is dispatch") == "this is dispatch,"
    assert clean_transcript("yes yes") == "yes yes"


def test_mock_stt_partial_and_final():
    async def run():
        m = MockSTT(["my eta is now five pm"])
        p = await m.transcribe(b"\x00\x00" * 16000, partial=True)
        f = await m.transcribe(b"\x00\x00" * 64000, partial=False)
        return p, f

    p, f = asyncio.run(run())
    assert not p.is_final and p.text and f.text == "my eta is now five pm" and f.is_final


def test_sentence_split_offsets():
    text = "Hi Ravi. Your ETA is 3.5 hours out, right? Mr. Lee is at gate 4!"
    spans = split_sentences(text)
    assert [s for s, _, _ in spans] == [
        "Hi Ravi.",
        "Your ETA is 3.5 hours out, right?",
        "Mr. Lee is at gate 4!",
    ]
    for s, a, b in spans:
        assert text[a:b] == s


def test_local_tts_streams_sentence_chunks():
    async def run():
        return [c async for c in LocalFallbackTTS().stream("First sentence here. Second one follows. Third.")]

    chunks = asyncio.run(run())
    assert len(chunks) == 3
    assert chunks[-1].is_last and not chunks[0].is_last
    assert all(c.duration_ms > 300 for c in chunks)
    assert all(len(c.pcm) % 2 == 0 for c in chunks)


def test_edge_tts_first_chunk_before_full_reply():
    async def run():
        tts = EdgeTTSBackend(timeout=15)
        out = []
        import time

        t0 = time.perf_counter()
        async for c in tts.stream(
            "Sentence one is short. Sentence two is also here. And a third sentence to finish."
        ):
            out.append((c, (time.perf_counter() - t0) * 1000))
        return out, tts

    out, tts = asyncio.run(run())
    assert len(out) == 3
    if out[0][0].backend == "edge-tts":
        assert out[0][1] <= out[-1][1] + 1
        assert out[0][0].duration_ms > 300


# ------------------------------------------------------------------ pipeline
class Recorder:
    def __init__(self):
        self.events = []

    async def emit(self, kind, payload):
        self.events.append((kind, payload))

    def json(self, type_=None):
        return [p for k, p in self.events if k == "json" and (type_ is None or p.get("type") == type_)]

    def audio(self):
        return [p for k, p in self.events if k == "audio"]


def make_pipeline(script, **cfg):
    rec = Recorder()
    s = StubDispatchSession("D-101")
    p = VoiceCallPipeline(
        s, create_vad(), MockSTT(script), LocalFallbackTTS(), rec.emit, "D-101", PipelineConfig(**cfg)
    )
    return p, s, rec


def test_stub_session_matches_protocol():
    assert isinstance(StubDispatchSession(), SessionProtocol)


def test_audio_turn_flow_partials_final_and_latency():
    async def run():
        p, s, rec = make_pipeline(["I'm stuck at the dock and my ETA is now 5 PM"])
        await p.start_call()
        await p.wait_for_reply()
        assert rec.json("call_started")
        stream = utterance_stream(driver_speech("I'm stuck at the dock, and my ETA is now 5 PM."))
        for fr in frames_of(stream, 1600):
            await p.feed_audio(fr)
            await asyncio.sleep(0)  # let partial tasks run
        # allow any pending partial to finish
        await asyncio.sleep(0.05)
        await p.wait_for_reply()
        await p.end_call()
        return p, s, rec

    p, s, rec = asyncio.run(run())
    finals = rec.json("final_transcript")
    assert finals and finals[-1]["text"] == "I'm stuck at the dock and my ETA is now 5 PM"
    assert finals[-1]["endpoint_silence_ms"] >= 400
    replies = [e for e in rec.json("agent_reply") if not e.get("greeting")]
    assert replies and "17:00" in replies[-1]["text"]
    assert rec.json("partial_transcript"), "expected at least one partial transcript"
    assert s.prefetched, "partials should trigger speculative prefetch"
    lat = [m["metrics"] for m in rec.json("latency_metrics") if m["metrics"].get("input") == "audio"]
    assert lat
    m = lat[-1]
    for key in ("vad_endpoint_ms", "stt_ms", "memory_rag_ms", "llm_ms", "tts_first_chunk_ms", "ttfa_ms"):
        assert m[key] is not None, key
    assert m["ttfa_ms"] >= m["tts_first_chunk_ms"] >= 0
    chunks = rec.json("audio_chunk")
    assert len(chunks) == len(rec.audio()) >= 2
    assert rec.json("call_summary")
    # memory superseded the old ETA
    st = s.get_inspector_state()
    assert st["memory"]["active"][0]["value"] == "17:00"
    assert any(f["status"] == "superseded" and f["value"] == "15:30" for f in st["memory"]["superseded"])


def test_vad_barge_in_during_agent_playback():
    async def run():
        p, s, rec = make_pipeline(["skip that, which gate do I use?"], partials_enabled=False)
        await p.start_call()
        # greeting is streaming/playing; wait until first audio chunk is out
        for _ in range(200):
            if rec.audio():
                break
            await asyncio.sleep(0.01)
        await p.wait_for_reply()
        assert p.agent_speaking()
        total = p.tracker.total_duration_ms
        played_before = len(rec.audio())
        # driver interrupts with real speech
        speech = driver_speech("Skip that, which gate do I use?")
        for fr in frames_of(speech + road_noise(1500), 1024):
            await p.feed_audio(fr)
        await asyncio.sleep(0.05)
        await p.wait_for_reply()
        return p, s, rec, total, played_before

    p, s, rec, total, played_before = asyncio.run(run())
    acks = [a for a in rec.json("barge_in_ack") if a.get("active")]
    assert acks, "VAD should have detected barge-in"
    a = acks[0]
    assert a["source"] == "vad"
    assert a["stop_latency_ms"] < 200
    assert a["played_ms"] < total
    assert s.barge_ins
    finals = rec.json("final_transcript")
    assert finals and "gate" in finals[-1]["text"]
    replies = [e for e in rec.json("agent_reply") if not e.get("greeting")]
    assert replies and "Gate 4" in replies[-1]["text"]


def test_text_turn_and_client_barge_in():
    async def run():
        p, s, rec = make_pipeline([])
        await p.start_call()
        await p.wait_for_reply()
        await p.text_turn("Which gate do I check in at?")
        await p.wait_for_reply()
        ev = await p.barge_in(source="client", played_ms=800)
        await p.text_turn("Do I need to pay a lumper fee?")
        await p.wait_for_reply()
        return p, s, rec, ev

    p, s, rec, ev = asyncio.run(run())
    assert ev is not None and ev.played_ms == 800
    replies = [e["text"] for e in rec.json("agent_reply") if not e.get("greeting")]
    assert "Gate 4" in replies[0]
    assert "lumper" in replies[1].lower()
    tcs = rec.json("tool_confirmation")
    assert isinstance(tcs, list)


def test_memory_toggle_changes_behaviour():
    async def run():
        s = StubDispatchSession("D-101")
        s.set_memory_enabled(False)
        r = await s.handle_utterance("my ETA is now 5 pm")
        return s, r

    s, r = asyncio.run(run())
    assert "updated your ETA from" not in r["reply"]
    assert s.get_inspector_state()["memory"]["active"][0]["value"] == "15:30"


@pytest.mark.parametrize("model", ["tiny.en"])
def test_faster_whisper_real_transcription(model):
    from dispatchvoice.voice.stt import FasterWhisperSTT

    async def run():
        stt = FasterWhisperSTT(model)
        return await stt.transcribe(driver_speech("Hi, this is Ravi. My ETA is now 4:30 PM."))

    tr = asyncio.run(run())
    assert tr.is_final
    if tr.text:
        assert "ravi" in tr.text.lower() or "eta" in tr.text.lower()

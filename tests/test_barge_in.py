import asyncio

from dispatchvoice.voice.barge_in import PlaybackTracker

TEXT = "Got it, I've updated your ETA to 5 PM. Your appointment is at 4 PM. I'll let the receiver know."


def build(now=1000.0):
    t = PlaybackTracker()
    t.start_reply(1, TEXT)
    # three sentence chunks
    s1 = "Got it, I've updated your ETA to 5 PM."
    s2 = "Your appointment is at 4 PM."
    s3 = "I'll let the receiver know."
    a1 = TEXT.index(s1)
    a2 = TEXT.index(s2)
    a3 = TEXT.index(s3)
    t.add_chunk(0, s1, a1, a1 + len(s1), 3000, now_ms=now)
    t.add_chunk(1, s2, a2, a2 + len(s2), 2000, now_ms=now + 500)
    t.add_chunk(2, s3, a3, a3 + len(s3), 2000, now_ms=now + 900)
    t.mark_generation_done()
    return t


def test_timeline_offsets():
    t = build()
    assert [c.start_ms for c in t.chunks] == [0.0, 3000.0, 5000.0]
    assert t.total_duration_ms == 7000.0


def test_split_before_any_playback():
    t = build()
    heard, cut, frac = t.split_at(0)
    assert heard == "" and cut == TEXT and frac == 0.0


def test_split_inside_first_chunk_snaps_to_word_boundary():
    t = build()
    # halfway through sentence 1 (~19 chars) -> must end on a whole word
    heard, cut, frac = t.split_at(1500)
    assert heard and TEXT.startswith(heard)
    assert not heard.endswith(("upd", "updat"))
    assert (heard + " " + cut).split() == TEXT.split()
    # boundary check: the char after prefix is a space or end
    assert len(heard) == len(TEXT) or TEXT[len(heard)] == " "


def test_split_at_chunk_boundary_is_sentence_end():
    t = build()
    heard, cut, _ = t.split_at(3000)
    assert heard == "Got it, I've updated your ETA to 5 PM."
    assert cut == "Your appointment is at 4 PM. I'll let the receiver know."


def test_split_in_second_chunk_and_after_end():
    t = build()
    heard, cut, _ = t.split_at(4000)  # halfway through sentence 2
    assert heard.startswith("Got it, I've updated your ETA to 5 PM. Your")
    assert len(heard) < len(TEXT)
    heard, cut, frac = t.split_at(9000)
    assert heard == TEXT and cut == "" and frac == 1.0


def test_split_is_monotonic():
    t = build()
    last = -1
    for ms in range(0, 7500, 100):
        heard, cut, _ = t.split_at(ms)
        assert len(heard) >= last
        last = len(heard)
        assert (heard + " " + cut).split() == TEXT.split()


def test_client_progress_preferred_over_wallclock():
    t = build(now=1000.0)
    t.report_progress(1200, reply_id=1, now_ms=5000.0)
    assert abs(t.estimated_played_ms(now_ms=5100.0) - 1300) < 1e-6
    # stale report for another reply is ignored
    t.report_progress(6000, reply_id=99, now_ms=5100.0)
    assert abs(t.estimated_played_ms(now_ms=5100.0) - 1300) < 1e-6


def test_wallclock_estimate_models_client_buffer():
    t = build(now=1000.0)
    est = t.estimated_played_ms(now_ms=3060.0)
    assert abs(est - 2000.0) < 1e-6
    assert t.estimated_played_ms(now_ms=100000.0) == t.total_duration_ms


def test_is_playing_window():
    t = build(now=1000.0)
    assert t.is_playing(now_ms=3000.0)
    assert not t.is_playing(now_ms=1000.0 + 60 + 7000 + 500)
    t.cancel()
    assert not t.is_playing(now_ms=3000.0)


def test_pipeline_barge_in_event_and_stop_latency():
    from dispatchvoice.voice.pipeline import VoiceCallPipeline
    from dispatchvoice.voice.session import StubDispatchSession
    from dispatchvoice.voice.stt import MockSTT
    from dispatchvoice.voice.tts import LocalFallbackTTS
    from dispatchvoice.voice.vad import EnergyVAD

    events = []

    async def emit(kind, payload):
        events.append(payload if kind == "json" else ("audio", len(payload)))

    async def run():
        s = StubDispatchSession("D-101")
        p = VoiceCallPipeline(s, EnergyVAD(), MockSTT(), LocalFallbackTTS(ms_per_char=80), emit, "D-101")
        await p.start_call()
        await p.wait_for_reply()
        assert p.agent_speaking()
        total = p.tracker.total_duration_ms
        ev = await p.barge_in(source="client", played_ms=total * 0.4)
        assert ev is not None
        full = p.tracker.full_text
        assert (ev.heard_prefix + " " + ev.cut_off_suffix).split() == full.split()
        assert 0 < len(ev.heard_prefix) < len(full)
        assert ev.stop_latency_ms < 50
        assert not p.tracker.active
        assert s.barge_ins and s.barge_ins[-1]["heard_prefix"] == ev.heard_prefix
        # nothing more is generated for the cancelled reply
        await asyncio.sleep(0.05)

    asyncio.run(run())
    acks = [e for e in events if isinstance(e, dict) and e.get("type") == "barge_in_ack"]
    assert acks and acks[-1]["active"] is True
    assert any(isinstance(e, dict) and e.get("type") == "stop_playback" for e in events)
    lat = [
        e
        for e in events
        if isinstance(e, dict) and e.get("type") == "latency_metrics" and "barge_in_stop_ms" in e["metrics"]
    ]
    assert lat

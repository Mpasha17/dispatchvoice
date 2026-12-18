import json

import pytest
from audio_fixtures import driver_speech, road_noise, utterance_stream
from fastapi.testclient import TestClient

from dispatchvoice.voice.stt import MockSTT
from dispatchvoice.voice.tts import LocalFallbackTTS
from dispatchvoice.web.server import create_app


@pytest.fixture(autouse=True)
def _isolated_db(tmp_path, monkeypatch):
    """Each test gets a freshly seeded TMS database."""
    monkeypatch.setenv("DISPATCHVOICE_DB", str(tmp_path / "dv_test.db"))


def make_client(script=None):
    app = create_app(stt=MockSTT(script or []), tts=LocalFallbackTTS())
    return TestClient(app)


def recv(ws):
    """Receive one logical message: JSON dict, or (meta, bytes) for audio chunks."""
    m = ws.receive()
    if m.get("bytes") is not None:
        return ("audio", m["bytes"])
    return ("json", json.loads(m["text"]))


def drain_until(ws, type_, limit=400, collected=None):
    """Read messages until a JSON event of ``type_`` arrives; return it."""
    pending_meta = None
    for _ in range(limit):
        kind, payload = recv(ws)
        if kind == "audio":
            if collected is not None:
                collected.append(("audio", pending_meta, payload))
            pending_meta = None
            continue
        if collected is not None:
            collected.append(("json", payload))
        if payload.get("type") == "audio_chunk":
            pending_meta = payload
            continue
        if payload.get("type") == type_:
            return payload
    raise AssertionError(f"did not receive {type_}")


def test_health_ready_and_ui():
    c = make_client()
    assert c.get("/healthz").json() == {"status": "ok"}
    r = c.get("/readyz").json()
    assert r["status"] == "ready" and r["vad"] in ("silero-onnx", "energy")
    ui = c.get("/")
    assert ui.status_code == 200
    assert "text/html" in ui.headers["content-type"]
    for needle in (
        "DispatchVoice",
        "/ws/call/",
        "AudioWorklet",
        "Interrupt",
        "toggle_memory",
        "toggle_rag",
        "playback_progress",
        "barge_in_ack",
        "Memory Facts",
        "RAG Grounding",
    ):
        assert needle in ui.text, needle


def test_directory_endpoints():
    c = make_client()
    drivers = c.get("/api/drivers").json()["drivers"]
    loads = c.get("/api/loads").json()["loads"]
    assert drivers and loads
    assert {"driver_id", "name"} <= set(drivers[0])
    assert "load_id" in loads[0]


def test_inspector_and_text_turn_endpoint():
    c = make_client()
    r = c.post(
        "/api/demo/text-turn", json={"driver_id": "D-101", "text": "My ETA is now 5 pm, stuck in traffic"}
    )
    assert r.status_code == 200
    j = r.json()
    assert "5:00 PM" in j["reply"]
    assert j["latency"]["ttfa_ms"] is not None
    st = c.get("/api/inspector/D-101").json()["state"]
    mem = st["memory"]
    active = [f for f in mem["active"] if f["key"] == "eta"]
    assert active and active[0]["value"] == "5:00 PM"
    old = [f for f in mem["superseded"] if f["key"] == "eta" and f["value"] == "7:30 PM"]
    # 7:30 PM -> 6:00 PM -> 5:00 PM chain: every old ETA is superseded and points at a newer fact
    assert old and all(f["status"] == "superseded" and f["superseded_by"] for f in old)


def test_kb_upload_text_and_file():
    c = make_client()
    r = c.post(
        "/api/kb/upload",
        data={"title": "Nagpur Hub Guide", "text": "Nagpur hub drivers enter through gate 7 only."},
    )
    assert r.status_code == 200 and r.json()["ok"]
    r = c.post(
        "/api/kb/upload",
        files={"file": ("sop.md", b"Reefer alarms must be reported to dispatch.", "text/markdown")},
    )
    assert r.status_code == 200
    assert c.post("/api/kb/upload", data={}).status_code == 400
    j = c.post("/api/demo/text-turn", json={"driver_id": "D-102", "text": "Which gate at Nagpur hub?"}).json()
    assert "gate 7" in j["reply"].lower()


def test_ws_text_turn_flow_and_latency():
    c = make_client()
    with c.websocket_connect("/ws/call/D-101") as ws:
        hello = ws.receive_json()
        assert hello["type"] == "hello" and hello["audio"]["sample_rate"] == 16000
        ws.send_json({"type": "start_call"})
        got = []
        drain_until(ws, "inspector_state", collected=got)
        drain_until(ws, "audio_end", collected=got)
        types = [g[1].get("type") for g in got if g[0] == "json"]
        assert "call_started" in types and "agent_reply" in types and "audio_end" in types
        audio = [g for g in got if g[0] == "audio"]
        metas = [g[1] for g in got if g[0] == "json" and g[1].get("type") == "audio_chunk"]
        assert audio and len(audio) == len(metas)
        for (_, meta, data), m2 in zip(audio, metas, strict=True):
            assert meta is m2
            assert abs(len(data) / 32.0 - meta["duration_ms"]) < 1.0  # 16 kHz * 2 bytes = 32 bytes/ms

        ws.send_json({"type": "playback_done", "reply_id": 1})
        got = []
        ws.send_json({"type": "text_utterance", "text": "Which gate do I check in at?"})
        drain_until(ws, "audio_end", collected=got)
        drain_until(ws, "latency_metrics", collected=got)
        evs = [g[1] for g in got if g[0] == "json"]
        final = [e for e in evs if e["type"] == "final_transcript"]
        assert final and final[0]["source"] == "text"
        reply = [e for e in evs if e["type"] == "agent_reply"][0]
        assert "gate" in reply["text"].lower()
        assert "[" not in reply["spoken_text"]  # citation not spoken
        lat = [e["metrics"] for e in evs if e["type"] == "latency_metrics" and e["metrics"].get("turn_id")]
        assert lat and lat[-1]["ttfa_ms"] is not None and lat[-1]["tts_first_chunk_ms"] is not None
        rag = [e for e in evs if e["type"] == "rag_hits"]
        assert rag and rag[-1]["hits"], "RAG hits should be reported for a facility question"

        ws.send_json({"type": "end_call"})
        summary = drain_until(ws, "call_summary")
        assert "summary" in summary


def test_ws_audio_turn_flow():
    c = make_client(["I'm stuck at the dock and my ETA is now 5 PM"])
    with c.websocket_connect("/ws/call/D-101") as ws:
        ws.receive_json()  # hello
        ws.send_json({"type": "start_call"})
        drain_until(ws, "inspector_state")
        drain_until(ws, "audio_end")
        # let greeting finish playing from the client's point of view
        ws.send_json({"type": "playback_done", "reply_id": 1})
        stream = utterance_stream(driver_speech("I'm stuck at the dock, and my ETA is now 5 PM."))
        for i in range(0, len(stream), 2048):
            ws.send_bytes(stream[i : i + 2048])
        got = []
        drain_until(ws, "audio_end", collected=got)
        drain_until(ws, "latency_metrics", collected=got)
        evs = [g[1] for g in got if g[0] == "json"]
        types = [e["type"] for e in evs]
        assert "vad_state" in types
        assert "partial_transcript" in types
        finals = [e for e in evs if e["type"] == "final_transcript"]
        assert finals and finals[0]["text"].startswith("I'm stuck")
        assert finals[0]["audio_ms"] > 1000
        lat = [
            e["metrics"]
            for e in evs
            if e["type"] == "latency_metrics" and e["metrics"].get("input") == "audio"
        ]
        assert lat
        for k in ("vad_endpoint_ms", "stt_ms", "memory_rag_ms", "llm_ms", "tts_first_chunk_ms", "ttfa_ms"):
            assert lat[-1][k] is not None, k
        mem = [e for e in evs if e["type"] == "memory_update"]
        assert mem
        assert [g for g in got if g[0] == "audio"]


def test_ws_client_barge_in_reports_heard_prefix():
    c = make_client()
    with c.websocket_connect("/ws/call/D-102") as ws:
        ws.receive_json()
        ws.send_json({"type": "start_call"})
        meta = None
        total = 0.0
        # wait for the first audio chunk of the greeting
        while True:
            kind, payload = recv(ws)
            if kind == "json" and payload.get("type") == "audio_chunk":
                meta = payload
            elif kind == "audio":
                break
        ws.send_json({"type": "playback_progress", "played_ms": 900, "reply_id": meta["reply_id"]})
        ws.send_json({"type": "barge_in", "played_ms": 900, "reply_id": meta["reply_id"]})
        got = []
        ack = drain_until(ws, "barge_in_ack", collected=got)
        assert ack["active"] is True
        assert ack["played_ms"] == 900
        assert ack["stop_latency_ms"] < 100
        full = ack["full_text"]
        assert (ack["heard_prefix"] + " " + ack["cut_off_suffix"]).split() == full.split()
        assert len(ack["heard_prefix"]) < len(full)
        stops = [g for g in got if g[0] == "json" and g[1].get("type") == "stop_playback"]
        assert stops
        # driver continues with a new utterance
        ws.send_json({"type": "text_utterance", "text": "Which gate do I check in at?"})
        reply = drain_until(ws, "agent_reply")
        assert "Bhiwandi" in reply["text"] or "gate" in reply["text"].lower()
        del total


def test_ws_vad_barge_in_from_microphone_audio():
    c = make_client(["skip that, which gate do I use?"])
    with c.websocket_connect("/ws/call/D-101") as ws:
        ws.receive_json()
        ws.send_json({"type": "start_call"})
        # wait until greeting audio starts
        while True:
            kind, payload = recv(ws)
            if kind == "audio":
                break
        speech = driver_speech("Skip that, which gate do I use?")
        stream = speech + road_noise(1600)
        for i in range(0, len(stream), 1024):
            ws.send_bytes(stream[i : i + 1024])
        got = []
        ack = drain_until(ws, "barge_in_ack", collected=got)
        assert ack["active"] is True and ack["source"] == "vad"
        got = []
        drain_until(ws, "final_transcript", collected=got)
        drain_until(ws, "audio_end", collected=got)
        evs = [g[1] for g in got if g[0] == "json"]
        finals = [e for e in evs if e["type"] == "final_transcript"]
        assert finals and "gate" in finals[-1]["text"]


def test_ws_toggles_and_unknown_message():
    c = make_client()
    with c.websocket_connect("/ws/call/D-103") as ws:
        ws.receive_json()
        ws.send_json({"type": "toggle_memory", "enabled": False})
        s = drain_until(ws, "settings")
        assert s["memory_enabled"] is False and s["applied"] is True
        st = drain_until(ws, "inspector_state")
        assert st["state"]["memory_enabled"] is False
        ws.send_json({"type": "toggle_rag", "enabled": False})
        s = drain_until(ws, "settings")
        assert s["rag_enabled"] is False
        drain_until(ws, "inspector_state")
        ws.send_json({"type": "start_call"})
        drain_until(ws, "inspector_state")
        drain_until(ws, "audio_end")
        ws.send_json({"type": "playback_done", "reply_id": 1})
        ws.send_json({"type": "text_utterance", "text": "Which gate do I check in at?"})
        got = []
        reply = drain_until(ws, "agent_reply", collected=got)
        drain_until(ws, "audio_end", collected=got)
        evs = [g[1] for g in got if g[0] == "json"]
        assert "security gate" not in reply["text"].lower() and "truck gate" not in reply["text"].lower()
        assert not [e for e in evs if e["type"] == "rag_hits" and e.get("hits")]
        ws.send_json({"type": "ping"})
        drain_until(ws, "pong")
        ws.send_text("not json")
        err = drain_until(ws, "error")
        assert "invalid" in err["message"]
        ws.send_json({"type": "nope"})
        err = drain_until(ws, "error")
        assert "unknown" in err["message"]


def test_ws_binary_before_call_is_ignored():
    c = make_client()
    with c.websocket_connect("/ws/call/D-101") as ws:
        ws.receive_json()
        ws.send_bytes(b"\x00\x00" * 512)
        ws.send_json({"type": "ping"})
        assert drain_until(ws, "pong")["type"] == "pong"


_ = pytest

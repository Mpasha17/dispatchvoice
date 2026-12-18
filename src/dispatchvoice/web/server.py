"""FastAPI server: REST endpoints + bidirectional call WebSocket.

WebSocket ``/ws/call/{driver_id}``

Client -> Server
  * binary frames: 16 kHz mono int16 PCM microphone audio
  * JSON: ``{"type": "start_call"}``, ``{"type": "text_utterance", "text": ...}``,
    ``{"type": "barge_in", "played_ms": ...}``, ``{"type": "playback_progress",
    "played_ms": ..., "reply_id": ...}``, ``{"type": "playback_done", "reply_id": ...}``,
    ``{"type": "end_call"}``, ``{"type": "toggle_memory", "enabled": bool}``,
    ``{"type": "toggle_rag", "enabled": bool}``, ``{"type": "set_voice", "voice": ...}``,
    ``{"type": "ping"}``

Server -> Client
  * JSON ``audio_chunk`` metadata immediately followed by one binary frame
    (16 kHz mono int16 PCM)
  * JSON events: ``hello``, ``call_started``, ``vad_state``, ``partial_transcript``,
    ``final_transcript``, ``agent_reply``, ``audio_start``, ``audio_end``,
    ``stop_playback``, ``barge_in_ack``, ``memory_update``, ``rag_hits``,
    ``inspector_state``, ``latency_metrics``, ``tool_confirmation``,
    ``call_summary``, ``settings``, ``error``, ``pong``
"""

from __future__ import annotations

import asyncio
import inspect
import io
import json
import logging
import os
import re
from collections.abc import Callable
from pathlib import Path
from typing import Annotated, Any

from fastapi import FastAPI, File, Form, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from dispatchvoice.voice.adapter import SessionAdapter, normalize_inspector
from dispatchvoice.voice.pipeline import PipelineConfig, VoiceCallPipeline
from dispatchvoice.voice.session import StubDirectory, call_session, maybe_await
from dispatchvoice.voice.stt import STTBackend, create_stt
from dispatchvoice.voice.tts import VOICES, TTSBackend, create_tts
from dispatchvoice.voice.vad import FrameVAD, create_vad

log = logging.getLogger(__name__)
STATIC_DIR = Path(__file__).parent / "static"

SessionFactory = Callable[[str], Any]


# --------------------------------------------------------------------------- engine binding
class EngineBinding:
    """Finds the core engine (sessions, TMS, RAG) if present, else uses the stub."""

    def __init__(self, session_factory: SessionFactory | None = None) -> None:
        self.stub = StubDirectory()
        self.session_factory = session_factory
        self.core: Any = None
        self.mode = "stub"
        if session_factory is not None:
            self.mode = "custom"
            return
        self._bind_core()

    def _bind_core(self) -> None:
        self.engine: Any = None
        factory_path = os.environ.get("DISPATCHVOICE_SESSION_FACTORY")
        if factory_path:
            mod_name, _, attr = factory_path.partition(":")
            try:
                mod = __import__(mod_name, fromlist=[attr or "_"])
                obj = getattr(mod, attr) if attr else mod
                self.session_factory = self._wrap_factory(obj)
                self.mode = f"core:{factory_path}"
                return
            except Exception as exc:
                log.warning("DISPATCHVOICE_SESSION_FACTORY %s failed: %s", factory_path, exc)
        try:
            from dispatchvoice.agent import DispatchVoiceEngine  # type: ignore

            self.engine = DispatchVoiceEngine(llm_backend=os.environ.get("DISPATCHVOICE_LLM") or None)
            self.session_factory = lambda driver_id: self.engine.session()
            self.mode = "core"
            return
        except Exception as exc:
            log.info("core engine not available (%s); using built-in stub session", exc)
        try:
            from dispatchvoice.agent.session import DispatchSession  # type: ignore

            self.session_factory = lambda driver_id: DispatchSession()
            self.mode = "core"
        except Exception:
            pass

    @staticmethod
    def _wrap_factory(obj: Any) -> SessionFactory:
        def factory(driver_id: str) -> Any:
            try:
                sig = inspect.signature(obj)
                if "driver_id" in sig.parameters:
                    return obj(driver_id=driver_id)
            except (TypeError, ValueError):
                pass
            return obj()

        return factory

    def new_session(self, driver_id: str) -> Any:
        if self.session_factory is None:
            return self.stub.session(driver_id)
        try:
            return SessionAdapter(self.session_factory(driver_id), driver_id)
        except Exception as exc:
            log.warning("core session factory failed (%s); using stub", exc)
            self.mode = "stub (core failed)"
            return self.stub.session(driver_id)

    # ---- directory -----------------------------------------------------------
    def _core_obj(self) -> Any:
        if getattr(self, "engine", None) is not None:
            return self.engine.store
        if self.core is None:
            try:
                from dispatchvoice.data.tms import TMSStore  # type: ignore

                self.core = TMSStore()
            except Exception:
                self.core = False
        return self.core or None

    @staticmethod
    def _dump(x: Any) -> Any:
        if hasattr(x, "model_dump"):
            return x.model_dump(mode="json")
        return x

    def drivers(self) -> list[dict]:
        core = self._core_obj()
        if core is not None:
            try:
                return [self._dump(d) for d in core.list_drivers()]
            except Exception as exc:
                log.debug("core list_drivers failed: %s", exc)
        return self.stub.drivers()

    def loads(self) -> list[dict]:
        core = self._core_obj()
        if core is not None:
            try:
                out = []
                for d in core.list_drivers():
                    did = d.driver_id if hasattr(d, "driver_id") else d["driver_id"]
                    out += [self._dump(ld) for ld in core.loads_for_driver(did)]
                if out:
                    return out
            except Exception as exc:
                log.debug("core loads failed: %s", exc)
        return self.stub.loads()

    def ingest(self, title: str, text: str) -> dict:
        core = self._core_obj()
        if getattr(self, "engine", None) is not None:
            try:
                doc_id = self.engine.rag.add_document(text, title=title)
                return {"doc_id": doc_id, "engine": "core"}
            except Exception as exc:
                log.debug("core ingest failed: %s", exc)
        if core is not None:
            try:
                from dispatchvoice.rag.hybrid import HybridRAG  # type: ignore

                rag = HybridRAG(core)
                doc_id = rag.add_document(text, title=title)
                return {"doc_id": doc_id, "engine": "core"}
            except Exception as exc:
                log.debug("core ingest failed: %s", exc)
        n = self.stub.ingest(title, text)
        return {"chunks": n, "engine": "stub"}


def _extract_text(filename: str, data: bytes) -> str:
    if filename.lower().endswith(".pdf"):
        try:
            from pypdf import PdfReader  # type: ignore

            return "\n\n".join((p.extract_text() or "") for p in PdfReader(io.BytesIO(data)).pages)
        except ImportError as exc:
            raise HTTPException(status_code=415, detail="PDF upload needs pypdf installed") from exc
    return data.decode("utf-8", errors="replace")


class TextTurnRequest(BaseModel):
    driver_id: str = "D-101"
    text: str
    memory_enabled: bool | None = None
    rag_enabled: bool | None = None


# --------------------------------------------------------------------------- app
def create_app(
    session_factory: SessionFactory | None = None,
    *,
    stt: STTBackend | None = None,
    tts: TTSBackend | None = None,
    vad_factory: Callable[[], FrameVAD] | None = None,
    pipeline_config: PipelineConfig | None = None,
) -> FastAPI:
    app = FastAPI(title="DispatchVoice", version="0.1.0")
    binding = EngineBinding(session_factory)
    state: dict[str, Any] = {
        "stt": stt,
        "tts": tts,
        "vad_factory": vad_factory or create_vad,
        "sessions": {},  # driver_id -> session (kept across calls so memory persists)
        "active_calls": 0,
    }

    def get_stt() -> STTBackend:
        if state["stt"] is None:
            state["stt"] = create_stt()
        return state["stt"]

    def get_tts(voice: str | None = None) -> TTSBackend:
        if voice:
            return create_tts(voice=voice)
        if state["tts"] is None:
            state["tts"] = create_tts()
        return state["tts"]

    def canonical_driver(driver_id: str) -> str:
        """Map legacy demo ids (D-101) onto the seeded TMS ids (DRV-101)."""
        m = re.fullmatch(r"D-(\d+)", driver_id or "")
        if m and binding.mode.startswith("core"):
            cand = f"DRV-{m.group(1)}"
            store = binding._core_obj()
            try:
                if store is not None and store.get_driver(cand) is not None:
                    return cand
            except Exception:  # pragma: no cover
                pass
        return driver_id

    def get_session(driver_id: str) -> Any:
        driver_id = canonical_driver(driver_id)
        if driver_id not in state["sessions"]:
            state["sessions"][driver_id] = binding.new_session(driver_id)
        return state["sessions"][driver_id]

    app.state.binding = binding
    app.state.dv = state

    @app.get("/")
    async def index() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html")

    @app.get("/ui")
    async def ui() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html")

    @app.get("/healthz")
    async def healthz() -> dict:
        return {"status": "ok"}

    @app.get("/readyz")
    async def readyz() -> JSONResponse:
        vad = state["vad_factory"]()
        stt_name = (
            state["stt"].name if state["stt"] is not None else (os.environ.get("DISPATCHVOICE_STT") or "auto")
        )
        tts_name = (
            state["tts"].name if state["tts"] is not None else (os.environ.get("DISPATCHVOICE_TTS") or "auto")
        )
        return JSONResponse(
            {
                "status": "ready",
                "engine": binding.mode,
                "vad": vad.name,
                "stt": stt_name,
                "tts": tts_name,
                "voices": VOICES,
                "active_calls": state["active_calls"],
            }
        )

    @app.get("/api/loads")
    async def loads() -> dict:
        return {"loads": binding.loads()}

    @app.get("/api/drivers")
    async def drivers() -> dict:
        return {"drivers": binding.drivers()}

    @app.get("/api/inspector/{driver_id}")
    async def inspector(driver_id: str) -> dict:
        session = get_session(driver_id)
        st = await call_session(session, "get_inspector_state", default={})
        return {"driver_id": driver_id, "state": normalize_inspector(st)}

    @app.post("/api/kb/upload")
    async def kb_upload(
        file: Annotated[UploadFile | None, File()] = None,
        title: Annotated[str | None, Form()] = None,
        text: Annotated[str | None, Form()] = None,
    ) -> dict:
        if file is not None:
            data = await file.read()
            body = _extract_text(file.filename or "upload.txt", data)
            title = title or file.filename or "Uploaded document"
        elif text:
            body = text
            title = title or "Uploaded document"
        else:
            raise HTTPException(status_code=400, detail="provide a file or text")
        if not body.strip():
            raise HTTPException(status_code=400, detail="document is empty")
        res = binding.ingest(title, body)
        return {"ok": True, "title": title, "chars": len(body), **res}

    @app.post("/api/demo/text-turn")
    async def demo_text_turn(req: TextTurnRequest) -> dict:
        """Text fallback when no microphone is available. Returns reply + inspector state."""
        session = get_session(req.driver_id)
        if req.memory_enabled is not None:
            await _set_toggle(session, "memory", req.memory_enabled)
        if req.rag_enabled is not None:
            await _set_toggle(session, "rag", req.rag_enabled)
        events: list[dict] = []

        async def emit(kind: str, payload: Any) -> None:
            if kind == "json":
                events.append(payload)

        pipe = VoiceCallPipeline(
            session,
            state["vad_factory"](),
            get_stt(),
            state["tts"] or _local_tts(),
            emit,
            canonical_driver(req.driver_id),
            pipeline_config,
        )
        if not getattr(session, "call_active", False):
            await pipe.start_call()
            await pipe.wait_for_reply()
        await pipe.text_turn(req.text)
        await pipe.wait_for_reply()
        reply = next((e["text"] for e in reversed(events) if e.get("type") == "agent_reply"), "")
        latency: dict[str, Any] = next(
            (e["metrics"] for e in reversed(events) if e.get("type") == "latency_metrics"), {}
        )
        st = await call_session(session, "get_inspector_state", default={})
        if hasattr(st, "model_dump"):
            st = st.model_dump(mode="json")
        return {
            "driver_id": req.driver_id,
            "driver_text": req.text,
            "reply": reply,
            "latency": latency,
            "state": st,
            "events": events,
        }

    @app.websocket("/ws/call/{driver_id}")
    async def ws_call(ws: WebSocket, driver_id: str) -> None:
        await ws.accept()
        send_lock = asyncio.Lock()

        async def emit(kind: str, payload: Any) -> None:
            try:
                if kind == "json":
                    if payload.get("type") == "audio_chunk":
                        # metadata is sent under the same lock as its binary frame below
                        pending_meta.append(payload)
                        return
                    async with send_lock:
                        await ws.send_json(payload)
                else:
                    async with send_lock:
                        if pending_meta:
                            await ws.send_json(pending_meta.pop(0))
                        await ws.send_bytes(payload)
            except Exception as exc:  # client gone
                log.debug("ws send failed: %s", exc)

        pending_meta: list[dict] = []
        driver_id = canonical_driver(driver_id)
        session = get_session(driver_id)
        pipe = VoiceCallPipeline(
            session, state["vad_factory"](), get_stt(), get_tts(), emit, driver_id, pipeline_config
        )
        state["active_calls"] += 1
        await ws.send_json(
            {
                "type": "hello",
                "driver_id": driver_id,
                "engine": binding.mode,
                "stt": pipe.stt.name,
                "tts": pipe.tts.name,
                "vad": pipe.vad.name,
                "voices": VOICES,
                "audio": {"format": "pcm16", "sample_rate": 16000, "channels": 1},
            }
        )
        try:
            while True:
                msg = await ws.receive()
                if msg.get("type") == "websocket.disconnect":
                    break
                if msg.get("bytes") is not None:
                    if pipe.call_active:
                        await pipe.feed_audio(msg["bytes"])
                    continue
                raw = msg.get("text")
                if not raw:
                    continue
                try:
                    data = json.loads(raw)
                except json.JSONDecodeError:
                    await emit("json", {"type": "error", "message": "invalid JSON"})
                    continue
                await _handle_control(pipe, session, data, emit, get_tts)
        except WebSocketDisconnect:
            pass
        finally:
            state["active_calls"] -= 1
            if pipe.call_active:
                try:
                    await pipe.end_call()
                except Exception:
                    pass

    if STATIC_DIR.is_dir():
        app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
    return app


def _local_tts() -> TTSBackend:
    from dispatchvoice.voice.tts import LocalFallbackTTS

    return LocalFallbackTTS()


async def _set_toggle(session: Any, which: str, enabled: bool) -> bool:
    for name in (f"set_{which}_enabled", f"toggle_{which}"):
        fn = getattr(session, name, None)
        if fn is not None:
            await maybe_await(fn(bool(enabled)))
            return True
    if hasattr(session, f"{which}_enabled"):
        setattr(session, f"{which}_enabled", bool(enabled))
        return True
    return False


async def _handle_control(
    pipe: VoiceCallPipeline,
    session: Any,
    data: dict,
    emit: Callable,
    get_tts: Callable[..., TTSBackend],
) -> None:
    t = data.get("type")
    try:
        if t == "start_call":
            if data.get("voice"):
                pipe.tts = get_tts(str(data["voice"]))
            if pipe.call_active:
                await pipe.end_call()
            await pipe.start_call()
        elif t == "text_utterance":
            if not pipe.call_active:
                await pipe.start_call()
                await pipe.wait_for_reply()
            await pipe.text_turn(str(data.get("text", "")))
            if data.get("wait", True):
                await pipe.wait_for_reply()
        elif t == "barge_in":
            pm = data.get("played_ms")
            await pipe.barge_in(source="client", played_ms=float(pm) if pm is not None else None)
        elif t == "playback_progress":
            pipe.playback_progress(float(data.get("played_ms", 0.0)), data.get("reply_id"))
        elif t == "playback_done":
            await pipe.playback_done(data.get("reply_id"))
        elif t == "end_call":
            if pipe.call_active:
                await pipe.end_call()
        elif t in ("toggle_memory", "toggle_rag"):
            which = "memory" if t == "toggle_memory" else "rag"
            enabled = bool(data.get("enabled", True))
            ok = await _set_toggle(session, which, enabled)
            await emit("json", {"type": "settings", which + "_enabled": enabled, "applied": ok})
            st = await call_session(session, "get_inspector_state", default={})
            if hasattr(st, "model_dump"):
                st = st.model_dump(mode="json")
            await emit("json", {"type": "inspector_state", "state": st})
        elif t == "set_voice":
            pipe.tts = get_tts(str(data.get("voice") or ""))
            await emit(
                "json", {"type": "settings", "voice": getattr(pipe.tts, "voice", None), "tts": pipe.tts.name}
            )
        elif t == "get_inspector":
            st = await call_session(session, "get_inspector_state", default={})
            if hasattr(st, "model_dump"):
                st = st.model_dump(mode="json")
            await emit("json", {"type": "inspector_state", "state": st})
        elif t == "ping":
            await emit("json", {"type": "pong"})
        else:
            await emit("json", {"type": "error", "message": f"unknown message type: {t}"})
    except Exception as exc:
        log.exception("control message failed")
        await emit("json", {"type": "error", "message": f"{t} failed: {type(exc).__name__}"})


app = create_app()


def main() -> None:  # pragma: no cover
    import uvicorn

    uvicorn.run(
        "dispatchvoice.web.server:app",
        host=os.environ.get("HOST", "0.0.0.0"),
        port=int(os.environ.get("PORT", "8000")),
    )


if __name__ == "__main__":  # pragma: no cover
    main()

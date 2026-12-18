# Changelog

## Unreleased

- LLM agent brain for `--llm gemini|groq|openrouter`: schema-constrained structured decisions (intent, tool
  actions, reply) replace reply-only rewording. Harness guards keep confirmation gates, temporal memory and
  injection refusal. Per-turn `decision_source` telemetry (`llm`, `deterministic`, `deterministic_fallback`).
- New `--llm openrouter` backend; Groq default model is now `openai/gpt-oss-20b` (the old default was retired).
- Retry with backoff on HTTP 429 for remote LLMs.
- `--suite unusual`: 6 colloquial-phrasing scenarios; eval reports count decision sources.

## 0.2.0

- Streaming voice pipeline: Silero ONNX VAD (with support for h/c and state ONNX exports), endpointing,
  faster-whisper / Groq / mock STT, edge-tts / local TTS, barge-in with heard-vs-cut-off tracking.
- FastAPI WebSocket server and browser console with live transcript, latency pills, memory and RAG inspector,
  KB upload, and memory/RAG toggles. `/` and `/ui` serve the console.
- CLI: `dispatchvoice serve` and `dispatchvoice eval` (same options as `python -m dispatchvoice.eval`).
- Simulated-caller eval: 24 scenarios, text and noisy-audio modes, full / no-memory / no-RAG configs, release gate.
- Docker image, docker compose, GitHub Actions CI (lint, types, tests, eval gate, Docker build and smoke test).
- Fixes: spoken-time parsing for Whisper formats ("3 45 PM", "215pm", "5-15 pm", "4.3pm"), JSON-safe memory
  updates over WebSocket, legacy `D-101` driver ids mapped to `DRV-101`, load picker prefers the active load.

## 0.1.0

- Core engine: seeded SQLite TMS, 4-tier temporal memory harness, hybrid BM25 + dense RAG, tool confirmation
  harness, LLM backends, `dispatchvoice demo`.

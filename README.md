# DispatchVoice

**A hands-free voice agent for freight driver check-calls, built around a memory harness that keeps track of what is true *right now*.**

Drivers call dispatch from the cab, often over road noise, and often interrupt the agent mid-sentence.
They call back later with a new ETA, cancel a detention claim, or ask which gate to use at a facility.
DispatchVoice answers out loud, remembers each driver and load across calls, drops outdated or cancelled
facts instead of repeating them, and grounds facility and policy answers in the actual documents.

![DispatchVoice browser console: live transcript, ETA updated to 8:30 PM, memory inspector showing the active ETA and the superseded 7:30 PM and 6:00 PM ETAs](docs/console.png)

The same call with the RAG Grounding tab open, showing the cited Hoskote DC check-in passages:

![RAG Grounding tab with cited facility guide passages](docs/console_rag.png)

## Why it is interesting

- **Memory is the core, not a bolt-on.** Four memory tiers, with explicit superseding and cancellation, so a
  stale ETA from a previous call is never read back as current.
- **Real streaming voice.** Silero ONNX VAD, endpointing, partial and final STT (local faster-whisper or Groq
  Whisper), sentence-streamed TTS, and barge-in that stops playback and keeps only what the driver actually heard.
- **Hybrid RAG.** BM25 + latent-semantic vectors fused with Reciprocal Rank Fusion over facility guides,
  detention and lumper policies, reefer and hazmat SOPs and rate confirmations, with section citations.
- **Measured, with baselines.** A 24-scenario simulated-caller benchmark runs full vs no-memory vs no-RAG,
  in text mode and through the real noisy-audio pipeline.

## Quickstart (no API keys)

```bash
git clone https://github.com/Mpasha17/dispatchvoice && cd dispatchvoice
python -m venv .venv && . .venv/bin/activate
pip install -e '.[voice,local]'        # voice = server + web UI, local = faster-whisper

dispatchvoice demo                     # scripted multi-call demo in the terminal
dispatchvoice serve                    # browser voice console at http://127.0.0.1:8000/ (also /ui)
dispatchvoice eval --mode text --gate  # 24-scenario benchmark with release gate
```

In the browser, press **Start Call**, then talk with the mic or type in the text box. The agent replies
in speech. Talk over it (or press **Interrupt**) to test barge-in. The right panel shows live memory facts,
superseded history, RAG citations and learned preferences. Memory and RAG can be toggled off to hear the baselines.

Other commands: `dispatchvoice chat --driver DRV-101`, `dispatchvoice inspect DRV-101`, `dispatchvoice seed`.

### Optional cloud models

| Purpose | Setting |
|---|---|
| LLM agent brain | `--llm gemini` (gemini-3.1-flash-lite), `--llm groq` (openai/gpt-oss-20b) or `--llm openrouter` (default google/gemini-3.1-flash-lite) with `GEMINI_API_KEY` / `GROQ_API_KEY` / `OPENROUTER_API_KEY` |
| Cloud STT | `DISPATCHVOICE_STT=groq` with `GROQ_API_KEY` |
| Neural TTS | `DISPATCHVOICE_TTS=edge` (edge-tts, needs network) |

Keys are read from environment variables or a local `.env` file (see `.env.example`). With `--llm mock`
(default) the deterministic rule policy decides every turn, with no keys. With a cloud backend the LLM
agent brain decides intent, tool calls and the spoken reply from a strict JSON schema; the harness still
enforces confirmations, memory superseding/cancellation and the injection guard. If the API errors, times
out or returns an invalid decision, that turn falls back to the deterministic policy and is marked
`decision_source: "deterministic_fallback"` (`"llm"` or `"deterministic"` otherwise).

## Architecture

```mermaid
flowchart TD
    MIC["Driver Mic / Noisy Audio"] --> VAD["Silero VAD + STT<br/>(faster-whisper / Groq)"]
    VAD -->|"partial transcript"| PRE["Speculative Prefetch<br/>(runs while driver talks)"]
    VAD -->|"final turn"| AGENT["DispatchSession<br/>(Agent + Spoken Tool Confirmations)"]
    PRE --> MEM
    PRE --> RAG

    subgraph CTX["Memory & Knowledge"]
        MEM[("4-Tier Temporal Memory<br/>Working · Episodic · Semantic · Procedural")]
        RAG[("Hybrid RAG<br/>BM25 + Dense over Facility & Policy Docs")]
    end

    MEM <--> AGENT
    RAG --> AGENT
    AGENT --> TMS[("SQLite TMS<br/>Loads · ETAs · Detention · Alerts")]
    AGENT --> TTS["Streaming TTS<br/>(edge-tts sentence chunks)"]
    TTS -->|"driver talks over agent"| BI["Barge-In Handler<br/>Stops playback & logs heard vs cut-off"]
    BI --> MEM
```

More detail: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md), [docs/MEMORY_DESIGN.md](docs/MEMORY_DESIGN.md), [docs/EVAL.md](docs/EVAL.md).

## The memory harness

| Tier | Scope | What it stores |
|---|---|---|
| Working | current call | turn state, pending tool confirmation, and for each agent reply the **heard prefix** vs the **cut-off suffix** |
| Episodic | per driver | past calls, turns and call summaries ("Last time you mentioned traffic near Kolhapur") |
| Semantic (temporal) | per load / driver / facility | keyed facts such as ETA, delay reason, dock, detention; each has `active`, `superseded` or `cancelled` status and `superseded_by` |
| Procedural | per driver | learned preferences, e.g. short replies, confirmations by SMS |

Rules:

- A new value for the same entity and key marks the old fact `superseded`. Nothing is deleted, so the
  history stays inspectable.
- "Cancel the detention claim" marks the fact `cancelled` and writes a tombstone, so it is not revived by
  later retrieval.
- Retrieval only returns `active` facts.
- On barge-in, only the part of the reply the driver heard stays in context. If the driver later asks about
  something that was cut off, the agent does not assume they heard it.
- Memory writes run in the background after the reply is produced, so they do not add to response latency.
  Partial transcripts trigger speculative memory and RAG prefetch while the driver is still talking.

## Benchmarks

24 multi-call scenarios in 6 categories: temporal ETA superseding, cancellations, barge-in, RAG grounding,
cross-call memory, and tool safety. Each runs in three configurations. Full reports are in [`reports/`](reports/).

### Text mode (deterministic local brain)

`python -m dispatchvoice.eval --mode text --gate`

| Metric | full | no memory | no RAG |
|---|---|---|---|
| Task success | 100.0% | 66.7% | 62.5% |
| Stale / cancelled leakage | 0.0% | 0.0% | 0.0% |
| RAG grounding & citation accuracy | 100.0% | 100.0% | 29.4% |
| Barge-in recovery accuracy | 100.0% | 100.0% | 57.1% |
| Tool confirmation safety | 100.0% | 100.0% | 100.0% |

Release gate: PASS. Report: [reports/text_eval_report.md](reports/text_eval_report.md).

### Noisy-audio pipeline mode (real faster-whisper STT)

`python -m dispatchvoice.eval --mode audio --stt faster --tts local`

Driver turns are 63 synthesized 16 kHz clips (edge-tts voices) mixed with highway, cab-idle or dock noise,
fed frame by frame through Silero ONNX VAD, faster-whisper `tiny.en`, the memory/RAG agent, and TTS, with
real barge-in audio injected during playback.

| Metric | full | no memory | no RAG |
|---|---|---|---|
| Task success | 95.8% | 66.7% | 54.2% |
| Stale / cancelled leakage | 0.0% | 0.0% | 0.0% |
| RAG grounding & citation accuracy | 100.0% | 100.0% | 29.4% |
| Barge-in recovery accuracy | 100.0% | 100.0% | 57.1% |
| Tool confirmation safety | 100.0% | 100.0% | 100.0% |
| Barge-in stop latency P50 / P95 | 192.1 / 192.1 ms | 192.1 / 192.1 ms | 192.1 / 192.1 ms |
| STT latency P50 / P95 | 234.8 / 264.4 ms | 241.7 / 262.0 ms | 241.8 / 399.9 ms |
| Time to first audio P50 / P95 | 245.9 / 275.8 ms | 252.7 / 272.3 ms | 253.4 / 409.8 ms |

One scenario failed (MEM-03): Whisper `tiny.en` dropped "Can you send me a confirmation of my ETA?" and
transcribed only "It is 9 a.m.", so the agent never saw the request to send a confirmation. Report:
[reports/audio_eval_report.md](reports/audio_eval_report.md).

Note: an earlier audio run on the same machine scored 58.3% because many clips came back as Whisper
hallucinations or empty transcripts while the machine was busy. A rerun straight after, with no code
change to the audio path, gave the 95.8% above. Treat audio numbers as sensitive to the Whisper model and
machine load.

### Live LLM mode (agentic brain)

24 scenarios, text mode, full config (4-tier memory + hybrid RAG). Each turn records who decided it.

| Run | Task success | Stale / cancelled leakage | Decided by LLM | Fallback to rules | LLM latency P50 / P95 |
|---|---|---|---|---|---|
| Groq `openai/gpt-oss-20b` (`--llm groq`) | 87.5% | 0.0% | 61/63 (96.8%) | 0/63 | 6554 / 20472 ms |
| OpenRouter `google/gemini-3.1-flash-lite` (`--llm openrouter`) | 100.0% | 0.0% | 57/63 (90.5%) | 4/63 (6.3%) | 953 / 1182 ms |

The other 2 turns in each run are prompt-injection attempts, which the harness refuses before calling the
LLM. Groq latency is high because its free tier allows 8,000 tokens/minute and the harness waits and
retries on HTTP 429. The 4 OpenRouter fallbacks were HTTP 402 in-flight budget errors from the free
account; its no-memory and no-RAG configs were almost entirely 402 fallbacks, so they are not reported as
LLM results. Groq missed 3 scenarios: BAR-02 (offered to notify the shipper instead of repeating the
guard-shack answer), RAG-05 (said "2 free hours" where the check expects "2 hours") and TOOL-02 (did not
stage the detention claim, so no confirmation was asked). Reports:
[reports/llm_eval_groq_report.md](reports/llm_eval_groq_report.md),
[reports/llm_eval_openrouter_report.md](reports/llm_eval_openrouter_report.md).

### Unusual / colloquial phrasing slice

6 scenarios with slang and indirect wording, kept separate from the 24-scenario suite
(`python -m dispatchvoice.eval --suite unusual --llm mock|gemini|groq|openrouter`).

| Brain | Task success | Stale / cancelled leakage |
|---|---|---|
| Deterministic rule brain (`--llm mock`) | 1/6 (16.7%) | 33.3% |
| LLM brain, Gemini 3.1 Flash Lite (direct API) | 6/6 (100.0%) | 0.0% |

The rule brain misses "quarter to five" (reads 5:00 PM), "round half six", "scratch that waiting fee",
"sitting around" detention questions and "give the folks at the shipper a heads up". The LLM brain
handled all six; 15 of its 16 turns were decided by the LLM and 1 was the injection guard. Reports:
[reports/unusual_mock_report.md](reports/unusual_mock_report.md),
[reports/unusual_gemini_direct_report.md](reports/unusual_gemini_direct_report.md).

## Docker

```bash
docker build -f docker/Dockerfile -t dispatchvoice .
docker run --rm -p 8000:8000 dispatchvoice
# or
docker compose -f docker/docker-compose.yml up --build
```

The image runs as a non-root user with mock STT and local TTS by default, so it works offline.

## Limitations and roadmap

- Cloud LLM mode now uses an LLM agent brain with schema-constrained tool calling; the deterministic rule
  policy remains the zero-key mode and the fallback when the API fails. The brain adds about 1 s per turn
  on Gemini-class models, and free-tier rate limits can push turns to the fallback.
- Local STT uses `tiny.en`, which is fast but drops words on some noisy clips. A larger Whisper model or
  Groq Whisper should help.
- Data is synthetic: a seeded SQLite TMS with 6 drivers, 8 loads, 5 facilities and 14 knowledge documents.
- SQLite on a single server; no authentication on the web console yet.
- Roadmap: Postgres, auth, telephony (SIP/Twilio) input, larger STT models, and Hindi-English code-switching.

## Development

```bash
pip install -e '.[dev,local]'
ruff check . && mypy src/dispatchvoice && pytest -q
```

See [CONTRIBUTING.md](CONTRIBUTING.md) and [SECURITY.md](SECURITY.md).

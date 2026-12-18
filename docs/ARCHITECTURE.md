# DispatchVoice architecture

DispatchVoice is a hands-free check-call voice agent for freight drivers. A driver
calls from the cab, talks over road noise, interrupts the agent mid-sentence, and
calls back later with a new ETA. The system has to stay fast, remember what is
*currently* true, and ground facility answers in real documents.

## Components

| Layer | Module | Responsibility |
|---|---|---|
| Voice pipeline | `dispatchvoice.voice` | Frame VAD (Silero ONNX, energy fallback), endpointing, partial + final STT (faster-whisper / Groq / mock), streaming TTS (edge-tts / local), barge-in detection and playback tracking |
| Session adapter | `dispatchvoice.voice.adapter` | Maps the core `DispatchSession` onto the voice layer's session protocol |
| Agent core | `dispatchvoice.agent` | LLM agent brain (`brain.py`) for cloud backends with schema-constrained tool calls, deterministic rule policy for `--llm mock` and fallback, spoken-confirmation tool harness |
| Memory harness | `dispatchvoice.memory` | Working, episodic, semantic (temporal) and procedural memory, caller-profile preload, speculative prefetch |
| Hybrid RAG | `dispatchvoice.rag` | BM25 + latent-semantic retrieval over facility guides, detention/lumper policies, reefer SOP and rate confirmations |
| TMS data | `dispatchvoice.data` | SQLite drivers, loads, facilities, detention logs, shipper alerts, audit log |
| Web UI | `dispatchvoice.web` | Browser mic/speaker call UI, live memory inspector, KB upload |
| Eval | `dispatchvoice.eval` | Noisy simulated-caller audio, 24 multi-call scenarios, 3-config benchmark, release gate |

## Streaming turn with speculative retrieval and barge-in

```mermaid
flowchart LR
    MIC[Driver mic<br/>cab / road noise] -->|16 kHz PCM frames| VAD[VAD<br/>Silero ONNX]
    VAD --> EP[Endpoint detector<br/>silence + completeness]
    VAD -->|partial every ~900 ms| PSTT[Partial STT]
    PSTT -->|partial transcript| PRE[Speculative prefetch<br/>memory + hybrid RAG]
    EP -->|end of turn| STT[Final STT<br/>Whisper]
    STT --> SESS[DispatchSession]
    PRE -.cached hits.-> SESS
    SESS --> WM[Working memory<br/>heard-only transcript]
    SESS --> MEM[(4-tier memory<br/>episodic / semantic / procedural)]
    SESS --> RAG[(Hybrid RAG<br/>BM25 + LSA)]
    SESS --> TOOLS[Tool harness<br/>spoken confirmation]
    MEM --- DB[(SQLite TMS)]
    TOOLS --- DB
    SESS --> TTS[Streaming TTS<br/>sentence chunks]
    TTS --> SPK[Playback to driver]
    VAD -->|driver speech while agent plays| BI[Barge-in detector]
    BI -->|stop playback| SPK
    BI -->|heard prefix / cut-off suffix| WM
```

## Latency budget

Voice turns feel broken above roughly 1.5 s from end of speech to first audio.
The pipeline hides retrieval time by starting memory/RAG lookup on partial
transcripts while the driver is still talking, preloads the caller profile at
call start, and streams TTS sentence by sentence so time-to-first-audio is the
first chunk, not the whole reply. The eval reports P50/P95 for STT, memory+RAG,
LLM and TTFA.

## Barge-in

While the agent is playing, incoming frames go to the barge-in detector instead
of the turn detector. After ~192 ms of sustained driver speech, playback is
stopped and the playback tracker splits the reply at the played position into a
*heard prefix* and a *cut-off suffix*. Only the heard prefix stays in working
memory, so later questions about the cut-off part are answered again instead of
"as I said".

## Evaluation

See [EVAL.md](EVAL.md). The harness compares `full`, `no_memory` and
`no_rag` on 24 multi-call scenarios in text mode (fast, CI) and audio mode
(noisy WAVs through the full pipeline).

## Dialogue decisions: LLM brain + deterministic harness

With `--llm gemini`, `--llm groq` or `--llm openrouter`, each turn sends the LLM the caller profile,
heard-only conversation (with cut-off text marked NOT HEARD after a barge-in), active memory facts,
cancelled/superseded facts, any pending confirmation and the top hybrid-RAG chunks with their
`source_section`. The model returns JSON matching a strict schema: `intent`, `actions` (update_eta,
log_detention, cancel_fact, request_dock_reschedule, notify_shipper, record_driver_preference,
escalate_to_human_dispatcher, confirm_pending_action, reject_pending_action) and `reply_text`.

The harness applies that decision through the same code paths as the rule policy:

- `notify_shipper`, `request_dock_reschedule` and detention claims over 2 hours always go through
  `ToolRegistry.propose`, so they are staged and need a spoken yes, even if the LLM asks to act now.
- A pending action is confirmed only if the driver's words are affirmative; an LLM confirm is vetoed when
  the words contain a negation or are a question.
- ETA writes supersede older ETAs; cancellations write tombstones. Facts the LLM wrote this turn are
  skipped by background regex extraction so a misread time cannot overwrite them.
- Replies that repeat a superseded ETA, or omit a cancelled dock swap on a status question, are corrected.
- Prompt-injection phrases are refused before the LLM is called.
- API error, timeout or invalid JSON -> deterministic policy for that turn, `decision_source` =
  `deterministic_fallback`.

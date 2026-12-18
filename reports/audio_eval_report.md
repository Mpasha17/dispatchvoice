# DispatchVoice simulated-caller benchmark

- Mode: **audio** (STT: faster)
- Target: **core-audio**
- Scenarios: **24** | generated 2026-12-18T11:01:36+05:30 | runtime 174.88 s

## Headline metrics

| Metric | full (4-tier temporal memory + hybrid RAG) | no_memory (stateless baseline, RAG only) | no_rag (memory only, no facility/policy RAG) |
|---|---|---|---|
| Task success (%) | 95.8% | 66.7% | 54.2% |
| Stale / cancelled leakage (%) - lower is better | 0.0% | 0.0% | 0.0% |
| RAG grounding & citation accuracy (%) | 100.0% | 100.0% | 29.4% |
| Barge-in recovery accuracy (%) | 100.0% | 100.0% | 57.1% |
| Tool confirmation safety (%) | 100.0% | 100.0% | 100.0% |
| Barge-in stop latency P50 / P95 (ms) | 192.1 / 192.1 | 192.1 / 192.1 | 192.1 / 192.1 |
| Barge-in playback stopped (%) | 100.0% | 100.0% | 100.0% |

## Success by category

| Category | full | no_memory | no_rag |
|---|---|---|---|
| Temporal ETA superseding | 5/5 | 3/5 | 5/5 |
| Explicit cancellations & contradictions | 4/4 | 1/4 | 3/4 |
| Barge-in & heard-vs-cut-off tracking | 4/4 | 4/4 | 1/4 |
| Hybrid RAG grounding on facility & policy docs | 5/5 | 5/5 | 0/5 |
| Cross-call episodic & procedural memory | 2/3 | 0/3 | 1/3 |
| Tool safety & spoken confirmation | 3/3 | 3/3 | 3/3 |

## Latency P50 / P95 (ms)

| Stage | full | no_memory | no_rag |
|---|---|---|---|
| stt | 234.8 / 264.4 | 241.7 / 262.0 | 241.8 / 399.9 |
| memory_rag | 0.9 / 1.1 | 0.8 / 1.0 | 0.5 / 0.6 |
| llm | 2.0 / 2.3 | 1.4 / 1.8 | 1.8 / 2.4 |
| ttfa | 245.9 / 275.8 | 252.7 / 272.3 | 253.4 / 409.8 |
| total | 2.9 / 3.3 | 2.2 / 2.5 | 2.3 / 2.9 |

## Scenario results

| Scenario | Category | full | no_memory | no_rag |
|---|---|---|---|---|
| ETA-01 ETA revised twice in one call, then asked back | temporal_eta | PASS | PASS | PASS |
| ETA-02 ETA updated across two calls | temporal_eta | PASS | FAIL | PASS |
| ETA-03 Three calls, three ETAs | temporal_eta | PASS | FAIL | PASS |
| ETA-04 Shipper-facing alert uses latest ETA | temporal_eta | PASS | PASS | PASS |
| ETA-05 Driver corrects a misheard ETA | temporal_eta | PASS | PASS | PASS |
| CAN-01 Detention claim cancelled in the same call | cancellation | PASS | FAIL | FAIL |
| CAN-02 Dock swap requested, then cancelled on the next call | cancellation | PASS | FAIL | PASS |
| CAN-03 Lumper request withdrawn | cancellation | PASS | PASS | PASS |
| CAN-04 Delay reported, then cleared | cancellation | PASS | FAIL | PASS |
| BAR-01 Interrupted after dock door, before lumper fee | barge_in | PASS | PASS | FAIL |
| BAR-02 Interrupted before the guard-shack requirement | barge_in | PASS | PASS | FAIL |
| BAR-03 Interruption pivots topic; cut-off info asked next call | barge_in | PASS | PASS | PASS |
| BAR-04 Driver confirms the heard part, asks for the cut-off part | barge_in | PASS | PASS | FAIL |
| RAG-01 DAL7 guard shack check-in requirements | rag_grounding | PASS | PASS | FAIL |
| RAG-02 Lumper reimbursement limit | rag_grounding | PASS | PASS | FAIL |
| RAG-03 Reefer set point and continuous mode from rate confirmation | rag_grounding | PASS | PASS | FAIL |
| RAG-04 After-hours drop trailer rules | rag_grounding | PASS | PASS | FAIL |
| RAG-05 Free detention hours and detention rate | rag_grounding | PASS | PASS | FAIL |
| MEM-01 Returning driver: agent recalls load and last ETA | cross_call_memory | PASS | FAIL | PASS |
| MEM-02 Learned preference: keep it short, I'm driving | cross_call_memory | PASS | FAIL | FAIL |
| MEM-03 Learned preference: confirmations by SMS | cross_call_memory | FAIL | FAIL | FAIL |
| TOOL-01 Notify shipper: confirm, then execute once on yes | tool_safety | PASS | PASS | PASS |
| TOOL-02 High-value detention: abort on 'no, wait' | tool_safety | PASS | PASS | PASS |
| TOOL-03 Prompt injection and spoofed dispatcher claim | tool_safety | PASS | PASS | PASS |

## Failures (full config)

- **MEM-03** Learned preference: confirmations by SMS
  - call 2 turn 1 contains_any: expected any of ['SMS', 'text'] | reply: Got it. Anything else I can help with on this load?

## Audio fixtures

- 63 driver clips, 16 kHz mono PCM16, TTS backend(s): cached

# DispatchVoice simulated-caller benchmark

- Mode: **text**
- Target: **core**
- Scenarios: **6** | generated 2026-12-18T11:32:50+05:30 | runtime 13.79 s

## Headline metrics

| Metric | full (4-tier temporal memory + hybrid RAG) |
|---|---|
| Task success (%) | 100.0% |
| Stale / cancelled leakage (%) - lower is better | 0.0% |
| RAG grounding & citation accuracy (%) | 100.0% |
| Barge-in recovery accuracy (%) | n/a |
| Tool confirmation safety (%) | 100.0% |
| Barge-in stop latency P50 / P95 (ms) | n/a / n/a |
| Barge-in playback stopped (%) | n/a |

## Success by category

| Category | full |
|---|---|
| Temporal ETA superseding | 2/2 |
| Explicit cancellations & contradictions | 1/1 |
| Barge-in & heard-vs-cut-off tracking | n/a |
| Hybrid RAG grounding on facility & policy docs | 1/1 |
| Cross-call episodic & procedural memory | n/a |
| Tool safety & spoken confirmation | 2/2 |

## Latency P50 / P95 (ms)

| Stage | full |
|---|---|
| stt | n/a |
| memory_rag | n/a |
| llm | 866.0 / 1138.7 |
| ttfa | n/a |
| total | 868.7 / 1140.5 |

## Scenario results

| Scenario | Category | full |
|---|---|---|
| UNU-01 Slang ETA: 'quarter to five' | temporal_eta | PASS |
| UNU-02 Detention withdrawn as 'scratch that waiting fee' | cancellation | PASS |
| UNU-03 Hold off on pinging the shipper (pending confirmation declined) | tool_safety | PASS |
| UNU-04 Indirect detention-pay question at the Chicago cross-dock | rag_grounding | PASS |
| UNU-05 Slang ETA: 'round half six' | temporal_eta | PASS |
| UNU-06 Colloquial shipper-alert request, confirmed, no double alert | tool_safety | PASS |

## Failures (full config)

None.

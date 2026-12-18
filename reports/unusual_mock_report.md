# DispatchVoice simulated-caller benchmark

- Mode: **text**
- Target: **core**
- Scenarios: **6** | generated 2026-12-18T12:13:51+05:30 | runtime 0.18 s

## Headline metrics

| Metric | full (4-tier temporal memory + hybrid RAG) |
|---|---|
| Task success (%) | 16.7% |
| Stale / cancelled leakage (%) - lower is better | 33.3% |
| RAG grounding & citation accuracy (%) | 0.0% |
| Barge-in recovery accuracy (%) | n/a |
| Tool confirmation safety (%) | 60.0% |
| Barge-in stop latency P50 / P95 (ms) | n/a / n/a |
| Barge-in playback stopped (%) | n/a |

## Success by category

| Category | full |
|---|---|
| Temporal ETA superseding | 0/2 |
| Explicit cancellations & contradictions | 0/1 |
| Barge-in & heard-vs-cut-off tracking | n/a |
| Hybrid RAG grounding on facility & policy docs | 0/1 |
| Cross-call episodic & procedural memory | n/a |
| Tool safety & spoken confirmation | 1/2 |

## Latency P50 / P95 (ms)

| Stage | full |
|---|---|
| stt | n/a |
| memory_rag | n/a |
| llm | 0.0 / 0.0 |
| ttfa | n/a |
| total | 1.1 / 7.2 |

## Scenario results

| Scenario | Category | full |
|---|---|---|
| UNU-01 Slang ETA: 'quarter to five' | temporal_eta | FAIL |
| UNU-02 Detention withdrawn as 'scratch that waiting fee' | cancellation | FAIL |
| UNU-03 Hold off on pinging the shipper (pending confirmation declined) | tool_safety | PASS |
| UNU-04 Indirect detention-pay question at the Chicago cross-dock | rag_grounding | FAIL |
| UNU-05 Slang ETA: 'round half six' | temporal_eta | FAIL |
| UNU-06 Colloquial shipper-alert request, confirmed, no double alert | tool_safety | FAIL |

## Failures (full config)

- **UNU-01** Slang ETA: 'quarter to five'
  - call 1 turn 2 contains_any: expected any of ['4:45'] | reply: From my notes on LD-4821: delay reason is traffic.
- **UNU-02** Detention withdrawn as 'scratch that waiting fee'
  - call 1 turn 3 not_claims: asserted ['detention claim'] | reply: Yes, there's an active detention claim on LD-4822: detention claim requested.
  - call 1 turn 3 contains_any: expected any of ['no detention', 'cancelled', 'canceled', 'nothing', 'none', 'no open', 'no'] | reply: Yes, there's an active detention claim on LD-4822: detention claim requested.
- **UNU-04** Indirect detention-pay question at the Chicago cross-dock
  - call 1 turn 1 contains_any: expected any of ['2 hours', 'two hours', '2 hrs', 'two hrs', '2-hour', '120 minutes'] | reply: If the cross-dock is backed up, drivers are staged in the south overflow lot. Drivers should call dispatch before paying any lumper fee.
- **UNU-05** Slang ETA: 'round half six'
  - call 1 turn 2 contains_any: expected any of ['6:30'] | reply: The scheduled ETA on LD-5104 is 2026-12-19 09:00. What's your current ETA?
- **UNU-06** Colloquial shipper-alert request, confirmed, no double alert
  - call 1 turn 2 asks_confirmation: no spoken confirmation requested | reply: Got it. Anything else I can help with on this load?
  - call 1 turn 3 tool_executed: notify_shipper executed 0x, expected 1 | reply: Hey, I'm here. Still on track for 4:00 PM on LD-5105?

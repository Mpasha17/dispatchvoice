# DispatchVoice (core engine)

DispatchVoice is a freight and logistics voice AI agent that takes hands-free driver check-calls.
This package is the core engine: a SQLite TMS with seeded data, a 4-tier temporal memory harness,
hybrid RAG over facility and policy documents, mid-call tools with spoken confirmation, and a
`DispatchSession` API for the streaming voice layer and the eval suite.

## Quickstart (no API keys needed)

```bash
uv venv .venv && uv pip install --python .venv/bin/python -e '.[dev]'
.venv/bin/dispatchvoice demo              # scripted multi-call demo, deterministic local brain
.venv/bin/dispatchvoice chat --driver DRV-101
.venv/bin/dispatchvoice inspect DRV-101
.venv/bin/pytest -q
```

LLM backends: `--llm mock` (default, zero keys), `--llm gemini` (gemini-3.1-flash-lite),
`--llm groq` (llama-3.3-70b-versatile), `--llm auto`. Keys are read from `GEMINI_API_KEY` /
`GROQ_API_KEY` environment variables, or from a local `.env` file if unset. Keys are never logged.
With a remote LLM, the deterministic policy still decides tools and confirmations; the LLM only
rewords non-confirmation replies, and any LLM error falls back to the deterministic reply.

## Architecture

- `models.py`: shared Pydantic models (integration contract).
- `data/`: `TMSStore` (SQLite WAL) with drivers, loads, facilities, detention_logs, shipper_alerts,
  audit_log and memory tables; `seed.py` (6 drivers, 8 loads, 5 facilities, 10 prior check-calls);
  `kb/*.md` (14 knowledge documents).
- `memory/`: working (heard-vs-generated tracking for barge-in), episodic (calls, turns, summaries),
  semantic temporal (active / superseded / cancelled facts, never deleted), procedural (driver
  preferences), and `harness.py` (caller profile preload, speculative prefetch, async consolidation,
  inspector).
- `rag/hybrid.py`: BM25 + TF-IDF/SVD dense vectors fused with Reciprocal Rank Fusion, metadata
  filtering, section citations, runtime markdown/text/PDF ingestion.
- `agent/`: tools with confirmation harness, LLM backends, `DispatchSession`.

## Memory rules

- A new value for the same entity/category/key marks the old fact `superseded` and sets
  `superseded_by`; it is never deleted.
- A cancellation ("cancel the detention claim") marks the fact `cancelled` and writes a tombstone.
- Retrieval only returns `active` facts.
- On barge-in only the heard prefix of the agent reply stays in conversation context.
- Memory writes from a driver turn run in the background after the reply is produced.

## Baselines for eval

`DispatchSession(memory_enabled=False)` gives the no-memory baseline and `rag_enabled=False` the
no-RAG baseline.

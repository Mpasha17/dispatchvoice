# Memory design

Driver check-calls are short, repeated and full of corrections: ETAs move,
detention claims are withdrawn, dock plans change. A memory that only appends
facts will eventually read an old ETA or a cancelled claim back to the driver.
DispatchVoice uses four tiers with explicit temporal state.

## The four tiers

| Tier | Scope | Stores | Lifetime |
|---|---|---|---|
| Working | current call | turn transcript, **heard** text only after barge-in, pending tool confirmation, cut-off suffix | one call |
| Episodic | per driver | one episode per call with summary, turn records, interrupted flags | permanent, summarised |
| Semantic | per load / driver / facility | keyed facts: ETA, delay, dock, detention, equipment, cancellation. Each fact has `status` = active / superseded / cancelled, `superseded_by`, source call and turn | permanent with history |
| Procedural | per driver | learned preferences: reply style (concise), contact method (SMS/email), language | permanent |

## Temporal rules

1. **Supersede, don't overwrite.** A new ETA for the same load marks the previous
   ETA `superseded` and links it to the new fact. History stays inspectable, but
   retrieval for "current" only returns `active` facts.
2. **Cancellation is a state change.** "Cancel the detention" marks the detention
   fact `cancelled`. Cancelled facts are never listed as active and the agent
   answers status questions with "cancelled / nothing on file".
3. **Heard vs said.** When the driver barges in, the agent turn's `text_heard`
   is the prefix actually played. Anything after the cut is not treated as
   delivered.
4. **Preferences are learned from speech.** "Keep it short, I'm driving" or "send
   confirmations by SMS" update procedural memory and apply on later calls.

## Retrieval path

- At call start the caller profile (active facts, last episodes, preferences) is
  preloaded so the greeting can mention the load and last ETA with no lookup.
- While the driver speaks, partial transcripts trigger speculative retrieval;
  the final turn reuses the cached result when the prefix matches.
- Hybrid RAG runs alongside memory for facility and policy questions and returns
  chunks with document title and section for citation.

## How memory is measured

The eval suite's headline memory metric is **stale / cancelled leakage**: the
share of leakage checks where a superseded ETA or a cancelled claim, swap,
lumper or delay is spoken as if current. The target is 0%. Cross-call scenarios
check that a returning driver is recognised with the right load and last ETA and
that preferences carry over. Baselines: `no_memory` (stateless) and `no_rag`.

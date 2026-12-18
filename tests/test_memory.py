import asyncio
import time

from conftest import say

from dispatchvoice.memory.extraction import extract_ops_rules
from dispatchvoice.memory.harness import estimate_tokens
from dispatchvoice.memory.semantic import SemanticMemory
from dispatchvoice.memory.working import WorkingMemory


def test_eta_three_updates_only_latest_active(store):
    sem = SemanticMemory(store)
    for v in ("4:00 PM", "5:15 PM", "6:45 PM"):
        sem.upsert_fact("LD-5230", "load", "eta", "eta", v)
    active = [f for f in sem.active_facts("LD-5230") if f.key == "eta"]
    assert [f.value for f in active] == ["6:45 PM"]
    hist = [f for f in sem.history("LD-5230") if f.key == "eta"]
    assert len(hist) == 4  # seeded 8:00 PM + 3 updates
    superseded = [f for f in hist if f.status == "superseded"]
    assert len(superseded) == 3
    ids = {f.fact_id for f in hist}
    assert all(f.superseded_by in ids for f in superseded)
    # chain: each superseded fact points to the one that replaced it
    by_val = {f.value: f for f in hist}
    assert by_val["8:00 PM"].superseded_by == by_val["4:00 PM"].fact_id
    assert by_val["5:15 PM"].superseded_by == by_val["6:45 PM"].fact_id
    assert sem.check_invariants() == []


def test_superseded_never_deleted(store):
    sem = SemanticMemory(store)
    before = len(sem.history("LD-4821"))
    sem.upsert_fact("LD-4821", "load", "eta", "eta", "9:00 PM")
    assert len(sem.history("LD-4821")) == before + 1
    old = [f for f in sem.history("LD-4821") if f.value == "7:30 PM"][0]
    assert old.status == "superseded" and old.valid_until is not None


def test_same_value_is_unchanged(store):
    sem = SemanticMemory(store)
    w = sem.upsert_fact("LD-4821", "load", "eta", "eta", "7:30 pm")
    assert w.action == "unchanged"


def test_seeded_superseded_eta_not_active(store):
    sem = SemanticMemory(store)
    vals = {f.value: f.status for f in sem.history("LD-4821") if f.key == "eta"}
    assert vals == {"6:00 PM": "superseded", "7:30 PM": "active"}


def test_cancellation_zero_stale_return(store, engine):
    sem = SemanticMemory(store)
    # seeded: Marcus cancelled his LD-4710 detention claim
    assert sem.current("LD-4710", "detention", "detention_claim") is None
    cancelled = [f for f in sem.history("LD-4710") if f.category == "detention"]
    assert cancelled and cancelled[0].status == "cancelled" and cancelled[0].superseded_by
    for q in ("detention claim", "detention", "claim status", "LD-4710 detention"):
        hits = sem.search(["LD-4710", "DRV-102"], q)
        assert not any(h.category == "detention" for h in hits)
        assert all(h.status == "active" for h in hits)
    h = engine.session().harness
    ids, _ = h.scope_entities("DRV-102", "LD-4710")
    assert all(f.status == "active" for f in h.semantic.search(ids, "detention claim"))


def test_cancel_then_new_claim(store):
    sem = SemanticMemory(store)
    sem.upsert_fact("LD-5105", "load", "detention", "detention_claim", "150 min")
    w = sem.cancel("LD-5105", "detention", "detention_claim", reason="driver cancelled")
    assert w.action == "cancelled"
    assert sem.current("LD-5105", "detention", "detention_claim") is None
    assert sem.cancel("LD-5105", "detention", "detention_claim") is None  # nothing to cancel
    sem.upsert_fact("LD-5105", "load", "detention", "detention_claim", "200 min")
    assert sem.current("LD-5105", "detention", "detention_claim").value == "200 min"


def test_rule_extractor():
    ops = extract_ops_rules("make it 4:30 instead of 6:00")
    assert [(o.category, o.value) for o in ops if o.category == "eta"] == [("eta", "4:30 PM")]
    ops = extract_ops_rules("Actually cancel the detention claim, they already paid")
    assert any(o.op == "cancel" and o.category == "detention" for o in ops)
    assert extract_ops_rules("loaded 22 pallets") == []
    assert any(o.key == "contact_method" and o.value == "sms" for o in extract_ops_rules("please text me updates"))


def test_barge_in_text_heard_truncation():
    wm = WorkingMemory(call_id="C1", driver_id="DRV-101")
    full = "Your ETA is 7:30 PM and detention is 2 hours free, then 75 dollars an hour."
    wm.add_agent_turn("T1", full)
    au = wm.barge_in("Your ETA is 7:30 PM and", "detention is 2 hours free, then 75 dollars an hour.", 820)
    assert au.text_generated == full
    assert au.text_heard == "Your ETA is 7:30 PM and"
    assert au.interrupted and au.barge_in_ms == 820
    ctx = wm.context_text()
    assert "detention is 2 hours free" not in ctx
    assert "cut off by driver" in ctx


def test_heard_previous_reply_truncates():
    wm = WorkingMemory(call_id="C1", driver_id="DRV-101")
    wm.add_agent_turn("T1", "Hello there driver, your load is ready.")
    wm.apply_heard_previous("Hello there")
    assert wm.last_agent.text_heard == "Hello there"
    assert "load is ready" not in wm.context_text()


async def test_barge_in_persisted_in_episode(engine):
    s = engine.session()
    g = await s.start_call("DRV-101")
    await s.on_barge_in("Hi Ramesh,", g.reply_text[len("Hi Ramesh,") :], 400)
    await say(s, "Make it 9 PM")
    turns = s.harness.episodic.turns(g.call_id)
    assert turns[0].was_interrupted and turns[0].text_heard == "Hi Ramesh," and turns[0].barge_in_ms == 400
    assert "I've got you on LD-4821 with ETA 7:30 PM" not in s.wm.context_text()
    assert s.wm.history[0]["interrupted"] is True
    await s.end_call()


async def test_caller_profile_under_800_tokens(engine):
    h = engine.session().harness
    for d in engine.store.list_drivers():
        p = h.preload_caller_profile(d.driver_id)
        assert p and estimate_tokens(p) < 800
        assert d.name in p
    p = h.preload_caller_profile("DRV-101")
    assert "7:30 PM" in p and "6:00 PM" in p  # active + superseded marked
    assert "do NOT state as current" in p


async def test_speculative_prefetch_latency_and_cache(engine):
    s = engine.session()
    await s.start_call("DRV-103", "LD-5104")
    partials = ["what is", "what is the detention", "what is the detention free", "reefer alarm what do I do"]
    lats = []
    for p in partials * 3:
        t = time.perf_counter()
        res = await s.harness.speculative_prefetch(p, "DRV-103", "LD-5104")
        lats.append((time.perf_counter() - t) * 1000)
        assert res.within_budget
    assert max(lats) < 50, lats
    await s.on_partial_transcript("what is the detention free time")
    await asyncio.sleep(0.02)
    r = await say(s, "What is the detention free time?")
    assert r.prefetch_cache_hit is True
    assert r.latency_breakdown_ms["retrieval"] < 50
    await s.end_call()


async def test_consolidation_runs_in_background(engine):
    s = engine.session()
    await s.start_call("DRV-102", "LD-4822")
    r = await s.handle_utterance("Running late, new ETA 4:15 PM")
    # reply already emitted; writes complete in background
    writes = await s.collect_memory_writes(r)
    assert any(w.fact.key == "eta" and w.fact.value == "4:15 PM" for w in writes)
    assert s.harness.semantic.current("LD-4822", "eta", "eta").value == "4:15 PM"
    await s.end_call()


async def test_inspector_shape(engine):
    s = engine.session()
    await s.start_call("DRV-101")
    await say(s, "Make it 8 PM instead of 7:30")
    st = s.get_inspector_state()
    for k in (
        "active_facts",
        "superseded_history",
        "episodes",
        "preferences",
        "recent_retrieval_traces",
        "graph",
        "caller_profile",
        "active_call",
    ):
        assert k in st
    assert any(f["value"] == "7:30 PM" and f["status"] == "superseded" for f in st["superseded_history"])
    assert st["invariants_ok"]
    assert st["preferences"]
    await s.end_call()


def test_procedural_preferences(engine):
    pm = engine.session().harness.procedural
    assert pm.get_preferences("DRV-102")["contact_method"] == "sms"
    row1 = pm.record_preference("DRV-104", "contact_method", "sms")
    row2 = pm.record_preference("DRV-104", "contact_method", "sms")
    assert row2["observations"] == row1["observations"] + 1 and row2["confidence"] >= row1["confidence"]

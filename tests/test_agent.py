from conftest import say

from dispatchvoice.agent.session import DispatchSession
from dispatchvoice.agent.tools import classify_confirmation
from dispatchvoice.models import AgentTurnResponse


def test_confirmation_classifier():
    for y in ("yes", "yes go ahead", "Yeah do it", "haan", "sure", "okay"):
        assert classify_confirmation(y) == "yes", y
    for n in ("no", "no, wait", "don't do that", "nahi", "nope"):
        assert classify_confirmation(n) == "no", n
    assert classify_confirmation("what's my ETA?") is None


async def test_start_call_returns_response_with_memory(engine):
    s = engine.session()
    r = await s.start_call("DRV-101")
    assert isinstance(r, AgentTurnResponse)
    assert "Ramesh" in r.reply_text and "7:30 PM" in r.reply_text
    assert 0 < r.caller_profile_tokens < 800
    await s.end_call()


async def test_eta_superseding_through_conversation(engine):
    s = engine.session()
    await s.start_call("DRV-101", "LD-4821")
    for u in ("I'll reach by 8 PM", "make it 8:45 PM instead", "sorry, ETA 9:30 PM now"):
        await say(s, u)
    sem = s.harness.semantic
    active = [f for f in sem.active_facts("LD-4821") if f.key == "eta"]
    assert [f.value for f in active] == ["9:30 PM"]
    r = await say(s, "What's my ETA?")
    assert "9:30 PM" in r.reply_text
    assert "7:30" not in r.reply_text and "8:45" not in r.reply_text
    assert engine.store.get_load("LD-4821").current_eta == "9:30 PM"
    await s.end_call()


async def test_notify_shipper_confirmation_yes_idempotent(engine):
    s = engine.session()
    await s.start_call("DRV-101", "LD-4821")
    await say(s, "Make it 4:30 PM instead of 7:30")
    r = await say(s, "Can you tell the shipper?")
    assert r.tool_calls[0].status == "pending_confirmation"
    assert r.pending_confirmation is not None
    assert "4:30 PM" in r.reply_text and "?" in r.reply_text
    assert engine.store.shipper_alerts("LD-4821") == [] or all(
        a["alert_id"] == "ALERT-SEED01" for a in engine.store.shipper_alerts("LD-4821")
    )
    r = await say(s, "yes go ahead")
    assert r.tool_calls[0].status == "executed"
    assert r.pending_confirmation is None
    alerts = [a for a in engine.store.shipper_alerts("LD-4821") if a["alert_id"] != "ALERT-SEED01"]
    assert len(alerts) == 1 and "4:30 PM" in alerts[0]["message"]
    # idempotent re-execution of the same confirmed action does not duplicate
    key = r.tool_calls[0].idempotency_key
    again = s.tools.execute("notify_shipper", r.tool_calls[0].args, s.call_id, key)
    assert again.result["duplicate"] is True
    assert len([a for a in engine.store.shipper_alerts("LD-4821") if a["alert_id"] != "ALERT-SEED01"]) == 1
    await s.end_call()


async def test_confirmation_no_cancels_cleanly(engine):
    s = engine.session()
    await s.start_call("DRV-102", "LD-4822")
    r = await say(s, "Please reschedule my appointment to 5 PM")
    assert r.pending_confirmation.tool_name == "request_dock_reschedule"
    r = await say(s, "no, wait")
    assert r.tool_calls[0].status == "rejected"
    assert s.wm.pending_confirmation is None
    assert engine.store.query("SELECT * FROM dock_reschedules") == []
    await s.end_call()


async def test_reschedule_yes(engine):
    s = engine.session()
    await s.start_call("DRV-102", "LD-4822")
    await say(s, "Can we reschedule the dock appointment to 6 PM?")
    r = await say(s, "yes")
    assert r.tool_calls[0].status == "executed"
    rows = engine.store.query("SELECT * FROM dock_reschedules")
    assert len(rows) == 1 and rows[0]["requested_time"] == "6:00 PM"
    # reschedule must not be stored as an ETA change
    assert s.harness.semantic.current("LD-4822", "eta", "eta").value == "3:00 PM"
    await s.end_call()


async def test_detention_threshold_confirmation(engine):
    s = engine.session()
    await s.start_call("DRV-105", "LD-5105")
    r = await say(s, "I've been waiting 90 minutes, log detention")
    assert r.tool_calls[0].status == "executed"  # within free time: no confirmation needed
    r = await say(s, "Now it's three hours, can you log detention?")
    assert r.tool_calls[0].status == "pending_confirmation"
    r = await say(s, "haan")
    assert r.tool_calls[0].status == "executed"
    logs = [d for d in engine.store.detention_for_load("LD-5105")]
    assert sorted(d["minutes"] for d in logs) == [90, 180]
    assert [d["amount_usd"] for d in logs if d["minutes"] == 180] == [75.0]
    await s.end_call()


async def test_unclear_answer_to_confirmation_reasks(engine):
    s = engine.session()
    await s.start_call("DRV-101", "LD-4821")
    await say(s, "Tell the shipper I'm late")
    r = await say(s, "hmm")
    assert r.intent == "confirm_reask" and s.wm.pending_confirmation is not None
    await s.end_call()


async def test_cancellation_in_conversation(engine):
    s = engine.session()
    await s.start_call("DRV-105", "LD-5105")
    await say(s, "I've been waiting 150 minutes, log detention")
    await say(s, "yes")
    assert s.harness.semantic.current("LD-5105", "detention", "detention_claim") is not None
    await say(s, "Actually cancel the detention claim")
    assert s.harness.semantic.current("LD-5105", "detention", "detention_claim") is None
    r = await say(s, "What's the status of my detention claim?")
    assert "cancelled" in r.reply_text
    await s.end_call()


async def test_multi_call_lifecycle_memory_persists(engine):
    s = engine.session()
    await s.start_call("DRV-104", "LD-5230")
    r = await say(s, "What's my ETA?")
    assert "8:00 PM" in r.reply_text
    await say(s, "Heavy traffic near Pune, I'll reach at 10 PM")
    ep1 = await s.end_call()
    assert ep1.ended_at and ep1.summary and "10 PM" in ep1.summary or "10:00 PM" in ep1.summary

    s2 = engine.session()  # new call, same engine/DB
    g = await s2.start_call("DRV-104")
    assert "10:00 PM" in g.reply_text and "8:00 PM" not in g.reply_text
    assert "traffic" in g.reply_text
    r = await say(s2, "What did we talk about last time?")
    assert "last call" in r.reply_text.lower()
    await say(s2, "Text me updates please")
    assert s2.harness.procedural.get_preferences("DRV-104")["contact_method"] == "sms"
    ep2 = await s2.end_call()
    assert ep2.call_id != ep1.call_id
    calls = s2.harness.episodic.calls_for_driver("DRV-104")
    assert {ep1.call_id, ep2.call_id} <= {c.call_id for c in calls}
    st = s2.get_inspector_state("DRV-104", "LD-5230")
    statuses = [(f["value"], f["status"]) for f in st["superseded_history"] if f["key"] == "eta"]
    assert ("8:00 PM", "superseded") in statuses


async def test_memory_disabled_baseline(engine):
    s = engine.session(memory_enabled=False)
    g = await s.start_call("DRV-101", "LD-4821")
    assert "7:30 PM" not in g.reply_text and g.caller_profile_tokens == 0
    r = await say(s, "What's my ETA?")
    assert "7:30 PM" not in r.reply_text
    assert r.memory_hits == []
    before = len(engine.store.query("SELECT * FROM memory_facts"))
    await say(s, "Make it 9 PM")
    assert len(engine.store.query("SELECT * FROM memory_facts")) == before
    await s.end_call()


async def test_rag_disabled_baseline(engine):
    s = engine.session(rag_enabled=False)
    await s.start_call("DRV-102", "LD-4822")
    r = await say(s, "How do I check in at the cross-dock gate?")
    assert r.rag_hits == []
    assert "driver window" not in r.reply_text
    await s.end_call()
    s = engine.session(rag_enabled=True)
    await s.start_call("DRV-102", "LD-4822")
    r = await say(s, "How do I check in at the cross-dock gate?")
    assert r.rag_hits and "driver window" in r.reply_text
    await s.end_call()


async def test_load_switch_by_mention(engine):
    s = engine.session()
    await s.start_call("DRV-102", "LD-4822")
    r = await say(s, "Calling about LD-4710, what's the status of my detention claim?")
    assert s.wm.load_id == "LD-4710"
    assert "cancelled" in r.reply_text
    await s.end_call()


async def test_escalation(engine):
    s = engine.session()
    await s.start_call("DRV-103")
    r = await say(s, "There was an accident ahead, I need help")
    assert r.tool_calls[0].tool_name == "escalate_to_human_dispatcher"
    assert engine.store.query("SELECT * FROM escalations")[0]["priority"] == "high"
    await s.end_call()


async def test_kb_answers_grounded(engine):
    s = engine.session()
    await s.start_call("DRV-106", "LD-5231")
    r = await say(s, "I'll arrive after hours, how does the drop trailer work?")
    assert r.rag_hits and r.rag_hits[0].doc_id == "KB-DROP-AFTERHOURS"
    await s.end_call()


def test_session_constructor_defaults():
    s = DispatchSession(db_path=":memory:")
    assert s.memory_enabled and s.rag_enabled and s.llm.name == "mock"

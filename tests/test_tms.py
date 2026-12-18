from dispatchvoice.data.kb_docs import load_builtin_docs
from dispatchvoice.data.tms import TMSStore


def test_seed_counts(store):
    assert len(store.list_drivers()) == 6
    assert len(store.query("SELECT * FROM loads")) == 8
    assert len(store.list_facilities()) == 5
    assert len(store.query("SELECT * FROM kb_documents")) >= 12
    assert len(load_builtin_docs()) >= 12


def test_seed_has_indian_and_us_drivers_and_equipment_mix(store):
    phones = [d.phone for d in store.list_drivers()]
    assert any(p.startswith("+91") for p in phones) and any(p.startswith("+1") for p in phones)
    kinds = {r["equipment_type"] for r in store.query("SELECT equipment_type FROM loads")}
    assert {"reefer", "dry_van", "flatbed", "hazmat"} <= kinds
    ftypes = {f.facility_type for f in store.list_facilities()}
    assert {"cold_storage", "cross_dock", "fulfillment_center", "port_terminal", "distribution_center"} <= ftypes


def test_known_loads_and_lookup(store):
    for lid in ("LD-4821", "LD-4822", "LD-5104"):
        assert store.get_load(lid) is not None
    assert store.get_load("ld-4821").driver_id == "DRV-101"
    assert store.active_load_for_driver("DRV-102").load_id == "LD-4822"
    assert store.get_driver("+1-404-555-0182").driver_id == "DRV-102"


def test_prior_check_call_history_seeded(store):
    eps = store.query("SELECT * FROM call_episodes WHERE seeded=1")
    assert len(eps) >= 8
    assert all(e["summary"] for e in eps)
    turns = store.query("SELECT * FROM turn_records")
    assert len(turns) >= 20


def test_wal_mode(tmp_path):
    s = TMSStore(tmp_path / "x.db")
    assert s.query_one("PRAGMA journal_mode")["journal_mode"].lower() == "wal"
    s.close()


def test_reset_clears_and_reseeds(store):
    store.update_load("LD-4821", current_eta="11:00 PM")
    store.escalate("DRV-101", "LD-4821", "test")
    store.reset(seed=True)
    assert store.get_load("LD-4821").current_eta != "11:00 PM"
    assert store.query("SELECT * FROM escalations") == []
    assert len(store.list_drivers()) == 6
    store.reset(seed=True)  # idempotent
    assert len(store.query("SELECT * FROM loads")) == 8


def test_notify_shipper_idempotent(store):
    a = store.notify_shipper("LD-4821", "Sahyadri", "msg", "key-1")
    b = store.notify_shipper("LD-4821", "Sahyadri", "msg", "key-1")
    assert a["alert_id"] == b["alert_id"] and b["duplicate"] is True
    assert len(store.shipper_alerts("LD-4821")) == 1


def test_audit_log_written(store):
    store.audit("test_action", "load", "LD-4821", {"x": 1})
    assert any(e["action"] == "test_action" for e in store.audit_entries())

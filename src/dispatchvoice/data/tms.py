"""SQLite TMS (transportation management) store: drivers, loads, facilities,
detention logs, shipper alerts, audit log, plus the memory tables used by the harness."""

from __future__ import annotations

import json
import sqlite3
import threading
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from dispatchvoice.models import Driver, Facility, Load

DEFAULT_DB_PATH = Path(__file__).resolve().parents[3] / "dispatchvoice.db"

SCHEMA = """
CREATE TABLE IF NOT EXISTS drivers (
  driver_id TEXT PRIMARY KEY, name TEXT NOT NULL, phone TEXT, carrier TEXT, home_base TEXT,
  equipment TEXT, truck_number TEXT, preferred_language TEXT DEFAULT 'en', notes TEXT
);
CREATE TABLE IF NOT EXISTS facilities (
  facility_id TEXT PRIMARY KEY, name TEXT NOT NULL, facility_type TEXT, city TEXT, address TEXT,
  hours TEXT, notes TEXT
);
CREATE TABLE IF NOT EXISTS loads (
  load_id TEXT PRIMARY KEY, driver_id TEXT REFERENCES drivers(driver_id), origin TEXT, destination TEXT,
  shipper TEXT, facility_id TEXT REFERENCES facilities(facility_id), appointment_time TEXT, current_eta TEXT,
  status TEXT, temp_requirement TEXT, detention_minutes INTEGER DEFAULT 0, notes TEXT,
  equipment_type TEXT DEFAULT 'dry_van'
);
CREATE TABLE IF NOT EXISTS detention_logs (
  detention_id TEXT PRIMARY KEY, load_id TEXT, driver_id TEXT, facility_id TEXT, arrival_time TEXT,
  minutes INTEGER, billable_minutes INTEGER, amount_usd REAL, status TEXT, bol_photo INTEGER DEFAULT 0,
  call_id TEXT, created_at TEXT
);
CREATE TABLE IF NOT EXISTS shipper_alerts (
  alert_id TEXT PRIMARY KEY, load_id TEXT, shipper TEXT, message TEXT, channel TEXT, status TEXT,
  idempotency_key TEXT UNIQUE, call_id TEXT, created_at TEXT
);
CREATE TABLE IF NOT EXISTS audit_log (
  audit_id INTEGER PRIMARY KEY AUTOINCREMENT, ts TEXT, actor TEXT, action TEXT, entity_type TEXT,
  entity_id TEXT, details TEXT, call_id TEXT
);
CREATE TABLE IF NOT EXISTS dock_reschedules (
  request_id TEXT PRIMARY KEY, load_id TEXT, facility_id TEXT, requested_time TEXT, reason TEXT,
  status TEXT, idempotency_key TEXT UNIQUE, call_id TEXT, created_at TEXT
);
CREATE TABLE IF NOT EXISTS escalations (
  escalation_id TEXT PRIMARY KEY, driver_id TEXT, load_id TEXT, reason TEXT, priority TEXT,
  status TEXT, call_id TEXT, created_at TEXT
);
CREATE TABLE IF NOT EXISTS call_episodes (
  call_id TEXT PRIMARY KEY, driver_id TEXT, load_id TEXT, started_at TEXT, ended_at TEXT,
  summary TEXT, turn_count INTEGER DEFAULT 0, seeded INTEGER DEFAULT 0
);
CREATE TABLE IF NOT EXISTS turn_records (
  turn_id TEXT PRIMARY KEY, call_id TEXT, seq INTEGER, speaker TEXT, text_spoken TEXT, text_heard TEXT,
  was_interrupted INTEGER DEFAULT 0, barge_in_ms INTEGER, timestamp TEXT
);
CREATE TABLE IF NOT EXISTS memory_facts (
  fact_id TEXT PRIMARY KEY, entity_id TEXT, entity_type TEXT, category TEXT, key TEXT, value TEXT,
  status TEXT, superseded_by TEXT, source_call_id TEXT, source_turn_id TEXT, confidence REAL,
  created_at TEXT, updated_at TEXT, valid_from TEXT, valid_until TEXT, evidence TEXT
);
CREATE INDEX IF NOT EXISTS idx_facts_entity ON memory_facts(entity_id, status);
CREATE TABLE IF NOT EXISTS driver_preferences (
  driver_id TEXT, key TEXT, value TEXT, confidence REAL, observations INTEGER, updated_at TEXT,
  PRIMARY KEY (driver_id, key)
);
CREATE TABLE IF NOT EXISTS retrieval_traces (
  trace_id INTEGER PRIMARY KEY AUTOINCREMENT, ts TEXT, call_id TEXT, driver_id TEXT, load_id TEXT,
  kind TEXT, query TEXT, latency_ms REAL, cache_hit INTEGER, results TEXT
);
CREATE TABLE IF NOT EXISTS kb_documents (
  doc_id TEXT PRIMARY KEY, title TEXT, facility_id TEXT, load_id TEXT, doc_type TEXT, text TEXT,
  source TEXT, created_at TEXT
);
CREATE TABLE IF NOT EXISTS schema_version (version INTEGER PRIMARY KEY);
"""
SCHEMA_VERSION = 1


def _now() -> str:
    return datetime.now(UTC).isoformat()


class TMSStore:
    """Thread-safe SQLite wrapper (WAL). One connection guarded by a re-entrant lock."""

    def __init__(self, db_path: str | Path | None = None):
        self.db_path = str(db_path) if db_path else str(DEFAULT_DB_PATH)
        if self.db_path != ":memory:":
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(self.db_path, check_same_thread=False, isolation_level=None)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA synchronous=NORMAL")
        self._conn.execute("PRAGMA foreign_keys=ON")
        self.init_schema()

    # ---- low level -------------------------------------------------------
    def init_schema(self) -> None:
        with self._lock:
            self._conn.executescript(SCHEMA)
            self._conn.execute("INSERT OR IGNORE INTO schema_version(version) VALUES (?)", (SCHEMA_VERSION,))

    def execute(self, sql: str, params: tuple | dict = ()) -> sqlite3.Cursor:
        with self._lock:
            return self._conn.execute(sql, params)

    def executemany(self, sql: str, seq) -> None:
        with self._lock:
            self._conn.executemany(sql, seq)

    def query(self, sql: str, params: tuple | dict = ()) -> list[dict[str, Any]]:
        with self._lock:
            return [dict(r) for r in self._conn.execute(sql, params).fetchall()]

    def query_one(self, sql: str, params: tuple | dict = ()) -> dict[str, Any] | None:
        rows = self.query(sql, params)
        return rows[0] if rows else None

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def reset(self, seed: bool = True) -> None:
        """Drop all rows (clean slate for tests/demo) and optionally reseed."""
        with self._lock:
            self._conn.execute("PRAGMA foreign_keys=OFF")
            try:
                tables = [r["name"] for r in self.query("SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'")]
                self._conn.execute("BEGIN")
                for t in tables:
                    self._conn.execute(f"DELETE FROM {t}")
                self._conn.execute("COMMIT")
            finally:
                self._conn.execute("PRAGMA foreign_keys=ON")
        if seed:
            from dispatchvoice.data.seed import seed_all

            seed_all(self)

    # ---- audit -------------------------------------------------------------
    def audit(
        self,
        action: str,
        entity_type: str,
        entity_id: str | None,
        details: Any = None,
        call_id: str | None = None,
        actor: str = "dispatchvoice",
    ) -> None:
        self.execute(
            "INSERT INTO audit_log(ts, actor, action, entity_type, entity_id, details, call_id) VALUES (?,?,?,?,?,?,?)",
            (
                _now(),
                actor,
                action,
                entity_type,
                entity_id,
                json.dumps(details, default=str) if details is not None else None,
                call_id,
            ),
        )

    def audit_entries(self, limit: int = 50) -> list[dict[str, Any]]:
        return self.query("SELECT * FROM audit_log ORDER BY audit_id DESC LIMIT ?", (limit,))

    # ---- drivers / loads / facilities -----------------------------------------
    def get_driver(self, driver_id: str) -> Driver | None:
        r = self.query_one("SELECT * FROM drivers WHERE driver_id=?", (driver_id,))
        if not r:
            r = self.query_one("SELECT * FROM drivers WHERE phone=? OR lower(name)=lower(?)", (driver_id, driver_id))
        return Driver(**r) if r else None

    def list_drivers(self) -> list[Driver]:
        return [Driver(**r) for r in self.query("SELECT * FROM drivers ORDER BY driver_id")]

    def get_load(self, load_id: str) -> Load | None:
        r = self.query_one("SELECT * FROM loads WHERE upper(load_id)=upper(?)", (load_id.strip(),))
        return Load(**r) if r else None

    def loads_for_driver(self, driver_id: str, active_only: bool = False) -> list[Load]:
        sql = "SELECT * FROM loads WHERE driver_id=?"
        if active_only:
            sql += " AND status NOT IN ('delivered','cancelled')"
        sql += " ORDER BY appointment_time"
        return [Load(**r) for r in self.query(sql, (driver_id,))]

    def active_load_for_driver(self, driver_id: str) -> Load | None:
        loads = self.loads_for_driver(driver_id, active_only=True)
        # prefer in_transit / at_facility over assigned/dispatched
        order = {"at_facility": 0, "loading": 0, "in_transit": 1, "delayed": 1}
        loads.sort(key=lambda x: order.get(x.status, 2))
        return loads[0] if loads else None

    def update_load(self, load_id: str, **fields: Any) -> Load | None:
        allowed = {"current_eta", "status", "detention_minutes", "notes", "appointment_time", "facility_id"}
        sets = {k: v for k, v in fields.items() if k in allowed}
        if sets:
            clause = ", ".join(f"{k}=?" for k in sets)
            self.execute(f"UPDATE loads SET {clause} WHERE load_id=?", (*sets.values(), load_id))
        return self.get_load(load_id)

    def get_facility(self, facility_id: str) -> Facility | None:
        r = self.query_one("SELECT * FROM facilities WHERE facility_id=?", (facility_id,))
        return Facility(**r) if r else None

    def list_facilities(self) -> list[Facility]:
        return [Facility(**r) for r in self.query("SELECT * FROM facilities ORDER BY facility_id")]

    def facility_for_load(self, load_id: str) -> Facility | None:
        load = self.get_load(load_id)
        return self.get_facility(load.facility_id) if load else None

    # ---- detention / alerts / reschedules / escalations ------------------------
    def log_detention(
        self,
        load_id: str,
        driver_id: str,
        facility_id: str | None,
        arrival_time: str | None,
        minutes: int,
        billable_minutes: int,
        amount_usd: float,
        bol_photo: bool = False,
        call_id: str | None = None,
        status: str = "logged",
    ) -> dict[str, Any]:
        did = f"DET-{uuid.uuid4().hex[:8].upper()}"
        self.execute(
            "INSERT INTO detention_logs(detention_id, load_id, driver_id, facility_id, arrival_time, minutes, "
            "billable_minutes, amount_usd, status, bol_photo, call_id, created_at) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
            (
                did,
                load_id,
                driver_id,
                facility_id,
                arrival_time,
                minutes,
                billable_minutes,
                amount_usd,
                status,
                int(bol_photo),
                call_id,
                _now(),
            ),
        )
        self.execute("UPDATE loads SET detention_minutes=? WHERE load_id=?", (minutes, load_id))
        self.audit(
            "log_detention",
            "load",
            load_id,
            {"detention_id": did, "minutes": minutes, "amount_usd": amount_usd},
            call_id,
        )
        return self.query_one("SELECT * FROM detention_logs WHERE detention_id=?", (did,))  # type: ignore[return-value]

    def detention_for_load(self, load_id: str) -> list[dict[str, Any]]:
        return self.query("SELECT * FROM detention_logs WHERE load_id=? ORDER BY created_at", (load_id,))

    def notify_shipper(
        self,
        load_id: str,
        shipper: str,
        message: str,
        idempotency_key: str,
        channel: str = "email",
        call_id: str | None = None,
    ) -> dict[str, Any]:
        existing = self.query_one("SELECT * FROM shipper_alerts WHERE idempotency_key=?", (idempotency_key,))
        if existing:
            existing["duplicate"] = True
            return existing
        aid = f"ALERT-{uuid.uuid4().hex[:8].upper()}"
        self.execute(
            "INSERT INTO shipper_alerts(alert_id, load_id, shipper, message, channel, status, idempotency_key, call_id, created_at)"
            " VALUES (?,?,?,?,?,?,?,?,?)",
            (aid, load_id, shipper, message, channel, "sent", idempotency_key, call_id, _now()),
        )
        self.audit("notify_shipper", "load", load_id, {"alert_id": aid, "message": message}, call_id)
        row = self.query_one("SELECT * FROM shipper_alerts WHERE alert_id=?", (aid,))
        row["duplicate"] = False  # type: ignore[index]
        return row  # type: ignore[return-value]

    def shipper_alerts(self, load_id: str | None = None) -> list[dict[str, Any]]:
        if load_id:
            return self.query("SELECT * FROM shipper_alerts WHERE load_id=? ORDER BY created_at", (load_id,))
        return self.query("SELECT * FROM shipper_alerts ORDER BY created_at")

    def request_dock_reschedule(
        self,
        load_id: str,
        facility_id: str | None,
        requested_time: str,
        reason: str,
        idempotency_key: str,
        call_id: str | None = None,
    ) -> dict[str, Any]:
        existing = self.query_one("SELECT * FROM dock_reschedules WHERE idempotency_key=?", (idempotency_key,))
        if existing:
            existing["duplicate"] = True
            return existing
        rid = f"RSCH-{uuid.uuid4().hex[:8].upper()}"
        self.execute(
            "INSERT INTO dock_reschedules(request_id, load_id, facility_id, requested_time, reason, status,"
            " idempotency_key, call_id, created_at)"
            " VALUES (?,?,?,?,?,?,?,?,?)",
            (rid, load_id, facility_id, requested_time, reason, "requested", idempotency_key, call_id, _now()),
        )
        self.audit("request_dock_reschedule", "load", load_id, {"request_id": rid, "requested_time": requested_time}, call_id)
        row = self.query_one("SELECT * FROM dock_reschedules WHERE request_id=?", (rid,))
        row["duplicate"] = False  # type: ignore[index]
        return row  # type: ignore[return-value]

    def escalate(
        self, driver_id: str, load_id: str | None, reason: str, priority: str = "normal", call_id: str | None = None
    ) -> dict[str, Any]:
        eid = f"ESC-{uuid.uuid4().hex[:8].upper()}"
        self.execute(
            "INSERT INTO escalations(escalation_id, driver_id, load_id, reason, priority, status, call_id, created_at)"
            " VALUES (?,?,?,?,?,?,?,?)",
            (eid, driver_id, load_id, reason, priority, "open", call_id, _now()),
        )
        self.audit("escalate_to_human_dispatcher", "driver", driver_id, {"escalation_id": eid, "reason": reason}, call_id)
        return self.query_one("SELECT * FROM escalations WHERE escalation_id=?", (eid,))  # type: ignore[return-value]

"""Procedural memory: learned driver preferences (language, reply style, contact method, equipment constraints)."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from dispatchvoice.data.tms import TMSStore


class ProceduralMemory:
    def __init__(self, store: TMSStore):
        self.store = store

    def get_preferences(self, driver_id: str) -> dict[str, str]:
        return {
            r["key"]: r["value"]
            for r in self.store.query("SELECT key, value FROM driver_preferences WHERE driver_id=? ORDER BY key", (driver_id,))
        }

    def get_preferences_detailed(self, driver_id: str) -> list[dict[str, Any]]:
        return self.store.query("SELECT * FROM driver_preferences WHERE driver_id=? ORDER BY key", (driver_id,))

    def record_preference(self, driver_id: str, key: str, value: str, confidence: float = 0.8) -> dict[str, Any]:
        """Upsert a preference; repeated observations raise confidence (capped at 0.99)."""
        cur = self.store.query_one("SELECT * FROM driver_preferences WHERE driver_id=? AND key=?", (driver_id, key))
        now = datetime.now(UTC).isoformat()
        if cur and cur["value"] == value:
            conf = min(0.99, max(cur["confidence"], confidence) + 0.05)
            obs = cur["observations"] + 1
        else:
            conf, obs = confidence, 1
        self.store.execute(
            "INSERT OR REPLACE INTO driver_preferences(driver_id, key, value, confidence, observations, updated_at) VALUES (?,?,?,?,?,?)",
            (driver_id, key, value, conf, obs, now),
        )
        self.store.audit("record_driver_preference", "driver", driver_id, {"key": key, "value": value})
        return self.store.query_one("SELECT * FROM driver_preferences WHERE driver_id=? AND key=?", (driver_id, key))  # type: ignore[return-value]

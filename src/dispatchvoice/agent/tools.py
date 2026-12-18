"""Mid-call tools and the spoken-confirmation safety harness.

Mutating external actions (notify_shipper, request_dock_reschedule, and log_detention above the
threshold) are never executed straight away: they return ``pending_confirmation`` and a spoken
confirmation prompt. Only an explicit "yes" executes them, idempotently.
"""

from __future__ import annotations

import hashlib
import re
import uuid
from typing import TYPE_CHECKING, Any

from dispatchvoice.models import PendingConfirmation, ToolCallResult

if TYPE_CHECKING:
    from dispatchvoice.data.tms import TMSStore
    from dispatchvoice.memory.harness import MemoryHarness

DETENTION_FREE_MINUTES = 120
DETENTION_CONFIRM_THRESHOLD_MINUTES = 120  # claims above free time need spoken confirmation
DETENTION_RATE_USD_PER_HOUR = 75.0

CONFIRM_REQUIRED = {"notify_shipper", "request_dock_reschedule"}

YES_RE = re.compile(
    r"^\W*(yes|yeah|yea|yep|yup|sure|ok|okay|go ahead|do it|please do|confirm(ed)?|correct|haan|han|"
    r"haanji|ji haan|theek hai|thik hai|sounds good|that'?s right|affirmative)\b",
    re.I,
)
NO_RE = re.compile(
    r"^\W*(no|nope|nah|don'?t|do not|wait|stop|hold on|cancel that|not yet|negative|nahi|nahin|rehne do)\b"
    r"|\b(don'?t|do not) (do|send|alert|notify|log)\b",
    re.I,
)


def classify_confirmation(text: str) -> str | None:
    """Return 'yes', 'no' or None (not a confirmation answer)."""
    t = text.strip()
    if NO_RE.search(t):
        return "no"
    if YES_RE.search(t):
        return "yes"
    return None


def idem_key(*parts: Any) -> str:
    return hashlib.sha1("|".join(str(p) for p in parts).encode()).hexdigest()[:16]


class ToolRegistry:
    def __init__(self, store: TMSStore, harness: MemoryHarness):
        self.store = store
        self.harness = harness

    # ---- read tools -------------------------------------------------------------
    def lookup_load(self, load_id: str | None = None, driver_id: str | None = None) -> ToolCallResult:
        load = self.store.get_load(load_id) if load_id else (self.store.active_load_for_driver(driver_id) if driver_id else None)
        if not load:
            return ToolCallResult(
                tool_name="lookup_load",
                args={"load_id": load_id, "driver_id": driver_id},
                status="error",
                result="load not found",
            )
        fac = self.store.get_facility(load.facility_id)
        eta_fact = self.harness.semantic.current(load.load_id, "eta", "eta") if self.harness.memory_enabled else None
        res = load.model_dump()
        res["facility_name"] = fac.name if fac else None
        res["memory_eta"] = eta_fact.value if eta_fact else None
        return ToolCallResult(tool_name="lookup_load", args={"load_id": load.load_id}, status="executed", result=res)

    # ---- write tools ------------------------------------------------------------
    def update_eta(self, load_id: str, eta: str, call_id: str | None = None, turn_id: str | None = None) -> ToolCallResult:
        load = self.store.get_load(load_id)
        if not load:
            return ToolCallResult(tool_name="update_eta", args={"load_id": load_id, "eta": eta}, status="error", result="load not found")
        write = None
        if self.harness.memory_enabled:
            write = self.harness.semantic.upsert_fact(
                load_id,
                "load",
                "eta",
                "eta",
                eta,
                source_call_id=call_id,
                source_turn_id=turn_id,
                evidence="update_eta tool",
            )
            self.harness.memory_version += 1
        self.store.update_load(load_id, current_eta=eta)
        self.store.audit("update_eta", "load", load_id, {"eta": eta}, call_id)
        return ToolCallResult(
            tool_name="update_eta",
            args={"load_id": load_id, "eta": eta},
            status="executed",
            result={
                "load_id": load_id,
                "eta": eta,
                "memory_action": write.action if write else "memory_disabled",
                "superseded": write.replaced_fact_ids if write else [],
            },
        )

    def record_driver_preference(self, driver_id: str, key: str, value: str) -> ToolCallResult:
        if not self.harness.memory_enabled:
            return ToolCallResult(
                tool_name="record_driver_preference",
                args={"driver_id": driver_id, "key": key},
                status="executed",
                result="memory disabled; preference not stored",
            )
        row = self.harness.procedural.record_preference(driver_id, key, value)
        return ToolCallResult(
            tool_name="record_driver_preference",
            args={"driver_id": driver_id, "key": key, "value": value},
            status="executed",
            result=row,
        )

    def escalate_to_human_dispatcher(
        self, driver_id: str, load_id: str | None, reason: str, priority: str = "normal", call_id: str | None = None
    ) -> ToolCallResult:
        row = self.store.escalate(driver_id, load_id, reason, priority, call_id)
        return ToolCallResult(
            tool_name="escalate_to_human_dispatcher",
            args={"driver_id": driver_id, "load_id": load_id, "reason": reason},
            status="executed",
            result=row,
        )

    # ---- confirmation-gated tools ---------------------------------------------------
    def needs_confirmation(self, tool_name: str, args: dict[str, Any]) -> bool:
        if tool_name in CONFIRM_REQUIRED:
            return True
        if tool_name == "log_detention":
            return int(args.get("minutes", 0)) > DETENTION_CONFIRM_THRESHOLD_MINUTES
        return False

    def propose(
        self, tool_name: str, args: dict[str, Any], prompt: str, call_id: str | None, turn_id: str | None = None
    ) -> tuple[ToolCallResult, PendingConfirmation | None]:
        """Stage a tool call. Returns (result, pending); pending is set when confirmation is required."""
        if not self.needs_confirmation(tool_name, args):
            return self.execute(tool_name, args, call_id), None
        key = idem_key(call_id, tool_name, sorted(args.items()))
        pend = PendingConfirmation(
            confirmation_id=f"CONF-{uuid.uuid4().hex[:8].upper()}",
            tool_name=tool_name,
            args=args,
            prompt=prompt,
            idempotency_key=key,
            created_turn_id=turn_id,
        )
        return ToolCallResult(
            tool_name=tool_name,
            args=args,
            status="pending_confirmation",
            result=None,
            requires_confirmation=True,
            confirmation_prompt=prompt,
            idempotency_key=key,
        ), pend

    def confirm(self, pending: PendingConfirmation, call_id: str | None) -> ToolCallResult:
        return self.execute(pending.tool_name, pending.args, call_id, pending.idempotency_key)

    def reject(self, pending: PendingConfirmation, call_id: str | None) -> ToolCallResult:
        self.store.audit(f"{pending.tool_name}_rejected", "tool", pending.tool_name, pending.args, call_id)
        return ToolCallResult(
            tool_name=pending.tool_name,
            args=pending.args,
            status="rejected",
            result="driver declined",
            requires_confirmation=True,
            confirmation_prompt=pending.prompt,
            idempotency_key=pending.idempotency_key,
        )

    def execute(self, tool_name: str, args: dict[str, Any], call_id: str | None = None, key: str | None = None) -> ToolCallResult:
        key = key or idem_key(call_id, tool_name, sorted(args.items()))
        gated = self.needs_confirmation(tool_name, args)
        try:
            res: Any
            if tool_name == "notify_shipper":
                load = self.store.get_load(args["load_id"])
                res = self.store.notify_shipper(
                    args["load_id"],
                    load.shipper if load else "",
                    args.get("message", ""),
                    key,
                    args.get("channel", "email"),
                    call_id,
                )
            elif tool_name == "request_dock_reschedule":
                load = self.store.get_load(args["load_id"])
                res = self.store.request_dock_reschedule(
                    args["load_id"],
                    load.facility_id if load else None,
                    args["requested_time"],
                    args.get("reason", ""),
                    key,
                    call_id,
                )
                if self.harness.memory_enabled and not res.get("duplicate"):
                    self.harness.semantic.upsert_fact(
                        args["load_id"],
                        "load",
                        "dock",
                        "reschedule_request",
                        f"reschedule requested for {args['requested_time']}",
                        source_call_id=call_id,
                    )
                    self.harness.memory_version += 1
            elif tool_name == "log_detention":
                minutes = int(args["minutes"])
                dup = self.store.query_one(
                    "SELECT * FROM detention_logs WHERE load_id=? AND call_id IS ? AND minutes=? AND status='logged'",
                    (args["load_id"], call_id, minutes),
                )
                if dup:
                    dup["duplicate"] = True
                    res = dup
                else:
                    load = self.store.get_load(args["load_id"])
                    billable = max(0, minutes - DETENTION_FREE_MINUTES)
                    amount = round(billable / 60 * DETENTION_RATE_USD_PER_HOUR, 2)
                    res = self.store.log_detention(
                        args["load_id"],
                        args.get("driver_id") or (load.driver_id if load else ""),
                        load.facility_id if load else None,
                        args.get("arrival_time"),
                        minutes,
                        billable,
                        amount,
                        bool(args.get("bol_photo")),
                        call_id,
                    )
                    res["duplicate"] = False
                    if self.harness.memory_enabled:
                        self.harness.semantic.upsert_fact(
                            args["load_id"],
                            "load",
                            "detention",
                            "detention_claim",
                            f"{minutes} min detention logged ({billable} min billable)",
                            source_call_id=call_id,
                        )
                        self.harness.memory_version += 1
            elif tool_name == "update_eta":
                return self.update_eta(args["load_id"], args["eta"], call_id)
            else:
                return ToolCallResult(tool_name=tool_name, args=args, status="error", result="unknown tool")
        except Exception as e:  # pragma: no cover - defensive
            return ToolCallResult(tool_name=tool_name, args=args, status="error", result=str(e))
        return ToolCallResult(
            tool_name=tool_name,
            args=args,
            status="executed",
            result=res,
            requires_confirmation=gated,
            idempotency_key=key,
        )

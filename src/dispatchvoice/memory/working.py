"""Working memory: per-call turn state.

Key rule for voice: when a driver barges in, only the *heard* prefix of the agent's reply is
committed to the conversation context. The cut-off suffix is kept for the inspector but never
shown to the LLM as something the driver heard.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from dispatchvoice.models import PendingConfirmation


@dataclass
class AgentUtterance:
    turn_id: str
    text_generated: str
    text_heard: str
    interrupted: bool = False
    cut_off_suffix: str = ""
    barge_in_ms: int | None = None


@dataclass
class WorkingMemory:
    call_id: str
    driver_id: str
    load_id: str | None = None
    facility_id: str | None = None
    caller_profile: str = ""
    caller_profile_tokens: int = 0
    history: list[dict[str, Any]] = field(default_factory=list)  # {"role","text","turn_id","interrupted"}
    last_agent: AgentUtterance | None = None
    pending_confirmation: PendingConfirmation | None = None
    barge_ins: list[dict[str, Any]] = field(default_factory=list)
    turn_index: int = 0
    executed_idempotency_keys: set[str] = field(default_factory=set)

    def add_driver_turn(self, text: str, turn_id: str) -> None:
        self.turn_index += 1
        self.history.append({"role": "driver", "text": text, "turn_id": turn_id, "interrupted": False})

    def add_agent_turn(self, turn_id: str, text_generated: str) -> AgentUtterance:
        au = AgentUtterance(turn_id=turn_id, text_generated=text_generated, text_heard=text_generated)
        self.last_agent = au
        self.history.append({"role": "agent", "text": text_generated, "turn_id": turn_id, "interrupted": False})
        return au

    def apply_heard_previous(self, heard: str | None) -> None:
        """Voice layer reports how much of the previous reply was actually played."""
        if heard is None or self.last_agent is None or self.last_agent.interrupted:
            return
        if heard.strip() != self.last_agent.text_generated.strip():
            self._truncate_last_agent(heard, None, None)

    def barge_in(self, heard_prefix: str, cut_off_suffix: str, barge_in_ms: int | None) -> AgentUtterance | None:
        self.barge_ins.append(
            {
                "heard_prefix": heard_prefix,
                "cut_off_suffix": cut_off_suffix,
                "barge_in_ms": barge_in_ms,
                "turn_id": self.last_agent.turn_id if self.last_agent else None,
            }
        )
        return self._truncate_last_agent(heard_prefix, barge_in_ms, cut_off_suffix)

    def _truncate_last_agent(self, heard_prefix: str, barge_in_ms: int | None, cut_off: str | None) -> AgentUtterance | None:
        au = self.last_agent
        if au is None:
            return None
        heard = (heard_prefix or "").rstrip()
        au.text_heard = heard
        au.interrupted = True
        au.barge_in_ms = barge_in_ms
        if cut_off is None:
            gen = au.text_generated
            cut_off = gen[len(heard) :] if gen.startswith(heard) else gen
        au.cut_off_suffix = cut_off or ""
        for h in reversed(self.history):
            if h["turn_id"] == au.turn_id and h["role"] == "agent":
                h["text"] = f"{heard} --[cut off by driver]".strip() if heard else "--[cut off before driver heard anything]"
                h["interrupted"] = True
                break
        return au

    def context_messages(self, max_turns: int = 12) -> list[dict[str, str]]:
        return [{"role": h["role"], "text": h["text"]} for h in self.history[-max_turns:]]

    def context_text(self, max_turns: int = 12) -> str:
        return "\n".join(f"{'Driver' if m['role'] == 'driver' else 'Agent'}: {m['text']}" for m in self.context_messages(max_turns))

    def snapshot(self) -> dict[str, Any]:
        la = self.last_agent
        return {
            "call_id": self.call_id,
            "driver_id": self.driver_id,
            "load_id": self.load_id,
            "facility_id": self.facility_id,
            "turn_index": self.turn_index,
            "history": self.history,
            "last_agent": None
            if la is None
            else {
                "turn_id": la.turn_id,
                "text_generated": la.text_generated,
                "text_heard": la.text_heard,
                "interrupted": la.interrupted,
                "cut_off_suffix": la.cut_off_suffix,
                "barge_in_ms": la.barge_in_ms,
            },
            "pending_confirmation": self.pending_confirmation.model_dump() if self.pending_confirmation else None,
            "barge_ins": self.barge_ins,
        }

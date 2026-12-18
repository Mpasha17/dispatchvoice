"""Fact extraction: deterministic rule-based extractor (zero-key, fast) plus optional LLM extractor."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

from dispatchvoice.timeparse import find_times


@dataclass
class FactOp:
    """A memory operation extracted from a driver utterance."""

    op: str  # upsert | cancel
    entity_type: str
    category: str
    key: str
    value: str
    entity_id: str | None = None  # None -> resolved by harness (active load / driver / facility)
    confidence: float = 0.9
    evidence: str = ""
    extra: dict = field(default_factory=dict)


CANCEL_RE = re.compile(r"\b(cancel|cancelled|canceled|drop|withdraw|scratch|forget|never\s*mind|no longer|don'?t need|radd|radda?)\b", re.I)
NEG_CANCEL_RE = re.compile(r"\b(don'?t|do not|never)\s+(cancel|drop|withdraw)", re.I)

# self-corrections: "I said 6 PM but I meant 4 PM", "sorry, correction ... 4 PM"
MEANT_RE = re.compile(r"\b(i meant|we meant|meant to say|i mean|actually meant)\b", re.I)
CORRECTION_RE = re.compile(
    r"\b(i meant|we meant|meant to say|correction|sorry,? i said|i said .{0,30} but|actually,? i meant|rather)", re.I
)
# questions about the ETA on file are reads, not updates
QUESTION_RE = re.compile(
    r"^\W*(so |and |ok(ay)? |hey |well )?(what|which|when|who|is|are|do|does|did|can|could|would|have you|read)\b"
    r"|\b(what|which) (eta|time|arrival)\b|\bread (back|me)\b|\bon file\b|\?\s*$",
    re.I,
)

ETA_CUE_RE = re.compile(
    r"\b(eta|arriv\w*|reach\w*|get there|be there|there by|make it|made it|instead|push\w*|chang\w*|mov\w*|"
    r"updat\w*|new time|late|delay\w*|early|pahunch\w*|pahuch\w*|pohanch\w*|pohuch\w*|by)\b",
    re.I,
)

DELAY_REASONS = [
    (r"traffic|jam|congestion", "traffic"),
    (r"accident|crash|pile[- ]?up", "accident"),
    (r"breakdown|broke down|engine|flat tire|tyre|puncture|repair", "breakdown"),
    (r"weather|rain|snow|fog|storm|flood", "weather"),
    (r"road (?:closed|closure|block)|highway closed|rasta band", "road closure"),
    (r"fuel|diesel", "fuel stop"),
    (r"(?:waiting|wait|stuck|held|hold) (?:at|for) (?:the )?(?:shipper|pickup|loader|loading)", "held at shipper"),
    (r"loading (?:is )?slow|slow loading|still loading", "slow loading"),
    (r"hours of service|\bhos\b|out of hours|10[- ]hour break|34[- ]hour", "hours of service"),
    (r"checkpost|check post|toll", "checkpost/toll delay"),
]

DOCK_RE = re.compile(r"\b(dock|door)\s*(?:number|no\.?|#)?\s*(\d+|[a-z]\d+)\b", re.I)

PREF_PATTERNS = [
    ("contact_method", r"\b(?:text|sms|message) me\b", "sms"),
    ("contact_method", r"\b(?:by|via|over|through) (?:sms|text)\b|\bsms\b(?!.*\bnot sms\b)", "sms"),
    ("contact_method", r"\b(?:by|via|over|through) email\b(?!.*\bnot email\b)", "email"),
    ("reply_style", r"\bkeep it short\b|\bshort please\b|\bmake it short\b", "concise"),
    ("contact_method", r"\bemail me\b", "email"),
    ("contact_method", r"\b(?:don'?t|do not) (?:call|phone) me\b", "sms"),
    ("reply_style", r"\b(?:keep it|be) (?:short|brief|quick)\b|\bjust the short version\b", "concise"),
    ("reply_style", r"\b(?:give me|tell me) (?:all )?the details\b|\bfull details\b", "detailed"),
    ("language", r"\b(?:speak|talk) (?:in |to me in )?hindi\b|\bhindi me(?:in)? (?:baat|bolo)", "hi-en"),
    ("language", r"\b(?:speak|talk) (?:in )?english\b", "en"),
    ("language", r"\b(?:speak|talk) (?:in )?kannada\b", "kn-en"),
]


def _is_eta_question(text: str) -> bool:
    """True when every clause is a question (a trailing statement like 'It is 9 AM.' is not)."""
    parts = [p.strip() for p in re.split(r"(?<=[.!?])\s+", text.strip()) if p.strip()]
    if not parts:
        return False
    for p in parts:
        if re.search(r"\b(make it|change|push|move|update|new eta|instead)\b", p, re.I):
            return False
        if not (p.endswith("?") or QUESTION_RE.search(p.lower())):
            return False
    return True


def _sentences(text: str) -> list[str]:
    return [s.strip() for s in re.split(r"(?<=[.!?;])\s+|,\s+(?=and |but )", text) if s.strip()]


def extract_ops_rules(text: str) -> list[FactOp]:
    """Deterministic extraction of memory operations from a driver utterance."""
    ops: list[FactOp] = []
    low = text.lower()

    # ---- cancellations -------------------------------------------------------
    cancel = bool(CANCEL_RE.search(low)) and not NEG_CANCEL_RE.search(low)
    if cancel:
        if "detention" in low or "waiting charge" in low or "halting" in low:
            ops.append(FactOp("cancel", "load", "detention", "detention_claim", "cancelled", evidence=text))
        if re.search(r"\b(eta|arrival time)\b", low) and "detention" not in low:
            ops.append(FactOp("cancel", "load", "eta", "eta", "cancelled", evidence=text))
        if re.search(r"\b(reschedul\w*|dock appointment|appointment change)\b", low):
            ops.append(FactOp("cancel", "load", "dock", "reschedule_request", "cancelled", evidence=text))
        if re.search(r"\bload\b.*\bcancel|cancel.*\bload\b", low):
            ops.append(
                FactOp(
                    "cancel",
                    "load",
                    "cancellation",
                    "load_status",
                    "load cancelled",
                    evidence=text,
                    extra={"load_cancelled": True},
                )
            )

    # ---- ETA -------------------------------------------------------------------
    eta_cue = bool(ETA_CUE_RE.search(low))
    times = find_times(text)
    reschedule = bool(re.search(r"\b(reschedul\w*|appointment|appt|dock time)\b", low))
    correction = bool(CORRECTION_RE.search(low))
    question = _is_eta_question(text) and not correction
    if times and (eta_cue or correction) and not reschedule and not question and not (cancel and any(o.category == "eta" for o in ops)):
        chosen = None
        m_corr = MEANT_RE.search(low) or CORRECTION_RE.search(low)
        m_instead = re.search(r"\binstead of\b", low)
        if m_corr and [t for t in times if t[1] >= m_corr.end()]:
            chosen = [t for t in times if t[1] >= m_corr.end()][0]
        elif m_corr and len(times) >= 1:
            chosen = times[-1]
        elif m_instead and len(times) >= 2:
            before = [t for t in times if t[1] < m_instead.start()]
            chosen = before[-1] if before else times[0]
        else:
            m_make = re.search(
                r"\b(?:make it|change (?:it )?to|push (?:it )?to|move (?:it )?to|update (?:it )?to|new eta(?: is)?)\b",
                low,
            )
            if m_make:
                after = [t for t in times if t[1] >= m_make.end()]
                chosen = after[0] if after else times[-1]
            else:
                # prefer a time near an ETA cue word
                best, best_d = times[-1], 10**6
                for t in times:
                    for c in ETA_CUE_RE.finditer(low):
                        d = min(abs(t[1] - c.end()), abs(c.start() - t[2]))
                        if d < best_d:
                            best, best_d = t, d
                chosen = best
        if chosen:
            ops.append(FactOp("upsert", "load", "eta", "eta", chosen[0], evidence=text, confidence=0.92))

    # ---- delays ----------------------------------------------------------------
    reasons = [label for pat, label in DELAY_REASONS if re.search(pat, low)]
    if reasons and not cancel:
        loc = re.search(r"\b(?:near|around|outside|before|after|at)\s+([A-Z][\w.-]+(?:\s+[A-Z][\w.-]+)?)", text)
        val = ", ".join(dict.fromkeys(reasons))
        if loc and loc.group(1).lower() not in ("the", "i"):
            val += f" near {loc.group(1)}"
        ops.append(FactOp("upsert", "load", "delay", "delay_reason", val, evidence=text, confidence=0.85))
    elif re.search(r"\b(cleared|clear now|moving again|traffic is gone|fixed|repaired|resolved)\b", low) and re.search(
        r"\b(traffic|breakdown|road|accident|jam|delay\w*|truck)\b", low
    ):
        ops.append(FactOp("cancel", "load", "delay", "delay_reason", "cleared", evidence=text))

    # ---- dock --------------------------------------------------------------------
    dm = DOCK_RE.search(text)
    if dm and not any(o.key == "reschedule_request" for o in ops):
        dock = f"{dm.group(1).lower()} {dm.group(2).upper()}"
        tail = low[dm.end() : dm.end() + 25]
        head = low[max(0, dm.start() - 25) : dm.start()]
        if re.search(r"closed|blocked|occupied|not available", tail + head):
            val = f"{dock} closed"
        elif re.search(r"switch|moved|chang|assigned|go to|sent to|now at", head + low):
            val = f"assigned {dock}"
        else:
            val = f"at {dock}"
        ops.append(FactOp("upsert", "load", "dock", "dock", val, evidence=text, confidence=0.85))

    # ---- reefer / equipment --------------------------------------------------------
    if re.search(r"\b(reefer|temp\w*|box|pulp|alarm)\b", low) and not low.strip().endswith("?"):
        tm = re.search(r"(?<!ld-)(?<!ld)\b(\d{1,3})\s*(?:°|deg(?:rees)?)?\s*(f\b|c\b|fahrenheit|celsius)?", low)
        if re.search(r"alarm|excursion|went up|too warm|warm|spoil", low) and tm:
            dur = re.search(r"(\d+)\s*(?:minutes|mins|min)", low)
            val = f"box temp {tm.group(1)}{(chr(176) + tm.group(2)[0].upper()) if tm.group(2) else ''}"
            if dur:
                val += f" for ~{dur.group(1)} min"
            ops.append(FactOp("upsert", "load", "equipment", "reefer_excursion", val, evidence=text, confidence=0.85))
        elif re.search(r"\bset (?:to|at)|setting|set ?point\b", low) and tm:
            ops.append(
                FactOp(
                    "upsert",
                    "load",
                    "equipment",
                    "reefer_setting",
                    f"{tm.group(1)}{' F' if (tm.group(2) or '').startswith('f') else (' C' if tm.group(2) else '')}"
                    + (" continuous" if "continuous" in low else ""),
                    evidence=text,
                )
            )
    if re.search(r"\b(sleeper|no sleeper|team driver)\b", low):
        ops.append(FactOp("upsert", "driver", "equipment", "sleeper", text.strip()[:120], evidence=text, confidence=0.7))

    # ---- preferences --------------------------------------------------------------
    for key, pat, val in PREF_PATTERNS:
        if re.search(pat, low):
            ops.append(FactOp("upsert", "driver", "preference", key, val, evidence=text, confidence=0.85))

    # ---- requests: detention claim, dock swap, lumper ------------------------------------
    if (
        re.search(r"\bdetention\b", low)
        and re.search(r"\b(claim|log|file|want|request|put in|get)\b", low)
        and not cancel
        and not re.search(r"\b(is there|any detention|status|on file|do i have)\b", low)
    ):
        mins = re.search(r"(\d+)\s*(hours?|hrs?|minutes|mins)", low)
        ops.append(
            FactOp(
                "upsert",
                "load",
                "detention",
                "detention_claim",
                "detention claim requested" + (f" ({mins.group(0)})" if mins else ""),
                evidence=text,
                confidence=0.85,
            )
        )
    if (
        re.search(r"\b(swap|change|move|reschedul\w*|push)\b.*\b(dock|appointment|appt|slot)\b|\bdock swap\b", low)
        and not cancel
        or (re.search(r"\bswap\b", low) and re.search(r"\b(dock|appointment|slot)\b", low) and not cancel)
    ):
        slot = re.search(r"\b(afternoon|morning|evening|night|early|later|next day)\b", low)
        ops.append(
            FactOp(
                "upsert",
                "load",
                "dock",
                "dock_swap_request",
                "dock swap requested" + (f" to the {slot.group(1)} slot" if slot else ""),
                evidence=text,
                confidence=0.85,
            )
        )
    if (
        re.search(r"\blumper\b", low)
        and re.search(r"\b(need|set (one |it )?up|arrange|request|book|get)\b", low)
        and not cancel
        and not low.strip().endswith("?")
    ):
        ops.append(FactOp("upsert", "load", "equipment", "lumper_request", "lumper requested", evidence=text, confidence=0.85))
    if cancel:
        if re.search(r"\b(dock swap|swap|reschedul\w*)\b", low) and not any(o.op == "cancel" and o.key == "dock_swap_request" for o in ops):
            ops.append(FactOp("cancel", "load", "dock", "dock_swap_request", "cancelled", evidence=text))
        if "lumper" in low:
            ops.append(FactOp("cancel", "load", "equipment", "lumper_request", "cancelled", evidence=text))

    return ops


LLM_EXTRACT_PROMPT = """You extract freight check-call memory updates from ONE driver utterance.
Return JSON list of objects: {{"op":"upsert|cancel","entity_type":"driver|load|facility",
"category":"eta|delay|dock|detention|preference|equipment|cancellation",
"key":"...","value":"..."}}.
Use key "eta" with values like "4:30 PM". Use op "cancel" when the driver cancels something.
Return [] if nothing.
Utterance: {text}
JSON:"""


async def extract_ops_llm(text: str, llm) -> list[FactOp]:
    """Optional LLM extraction; falls back to [] on any failure."""
    try:
        raw = await llm.complete(LLM_EXTRACT_PROMPT.format(text=text), temperature=0.0, max_tokens=300)
        m = re.search(r"\[.*\]", raw, re.S)
        items = json.loads(m.group(0)) if m else []
        ops = []
        for it in items:
            ops.append(
                FactOp(
                    it.get("op", "upsert"),
                    it.get("entity_type", "load"),
                    it["category"],
                    it["key"],
                    str(it["value"]),
                    confidence=0.8,
                    evidence=text,
                )
            )
        return ops
    except Exception:
        return []

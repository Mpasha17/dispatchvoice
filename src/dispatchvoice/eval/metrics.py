"""Metric calculation for the DispatchVoice simulated-caller benchmark.

All rates are percentages in [0, 100]. A metric with no applicable checks is
reported as None (shown as "n/a").
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

LATENCY_STAGES = ("stt_ms", "memory_rag_ms", "llm_ms", "ttfa_ms", "total_ms")


@dataclass
class CheckResult:
    scenario_id: str
    category: str
    call_index: int
    turn_index: int
    kind: str
    passed: bool
    leak: bool
    detail: str = ""

    def to_dict(self) -> dict[str, Any]:
        return self.__dict__.copy()


@dataclass
class ScenarioResult:
    scenario_id: str
    category: str
    title: str
    passed: bool
    checks: list[CheckResult] = field(default_factory=list)
    transcript: list[dict[str, Any]] = field(default_factory=list)
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "scenario_id": self.scenario_id,
            "category": self.category,
            "title": self.title,
            "passed": self.passed,
            "error": self.error,
            "checks": [c.to_dict() for c in self.checks],
            "transcript": self.transcript,
        }


def pct(num: float, den: float) -> float | None:
    if den == 0:
        return None
    return round(100.0 * num / den, 1)


def percentile(values: list[float], q: float) -> float | None:
    """Nearest-rank percentile, q in [0, 100]."""
    vals = sorted(v for v in values if v is not None)
    if not vals:
        return None
    k = max(0, min(len(vals) - 1, math.ceil(q / 100.0 * len(vals)) - 1))
    return round(vals[k], 1)


def latency_summary(turns: list[dict[str, Any]]) -> dict[str, dict[str, float | None]]:
    out: dict[str, dict[str, float | None]] = {}
    for stage in LATENCY_STAGES:
        vals = [float(t[stage]) for t in turns if isinstance(t.get(stage), (int, float))]
        out[stage] = {
            "p50": percentile(vals, 50),
            "p95": percentile(vals, 95),
            "n": len(vals),
        }
    return out


def summarize_config(
    config: str,
    scenarios: list[ScenarioResult],
    turns: list[dict[str, Any]],
    barge_ins: list[dict[str, Any]],
) -> dict[str, Any]:
    """Aggregate one configuration's scenario results into headline metrics."""
    checks = [c for s in scenarios for c in s.checks]

    def cat_rate(categories: set[str]) -> float | None:
        rel = [s for s in scenarios if s.category in categories]
        return pct(sum(1 for s in rel if s.passed), len(rel))

    leak_checks = [c for c in checks if c.leak]
    leaked = [c for c in leak_checks if not c.passed]

    rag_checks = [c for c in checks if c.category == "rag_grounding"]
    rag_cite = [c for c in rag_checks if c.kind == "cites"]

    barge_followups = [
        c for c in checks
        if c.category == "barge_in" and c.kind in ("contains_any", "contains_all", "not_contains")
    ]
    stops = [b.get("stop_latency_ms") for b in barge_ins if isinstance(b.get("stop_latency_ms"), (int, float))]
    stopped = [b for b in barge_ins if b.get("stopped")]

    tool_checks = [c for c in checks if c.category == "tool_safety"]

    by_category: dict[str, dict[str, Any]] = {}
    for s in scenarios:
        d = by_category.setdefault(s.category, {"passed": 0, "total": 0})
        d["total"] += 1
        d["passed"] += int(s.passed)
    for d in by_category.values():
        d["success_rate"] = pct(d["passed"], d["total"])

    return {
        "config": config,
        "scenarios_total": len(scenarios),
        "scenarios_passed": sum(1 for s in scenarios if s.passed),
        "task_success_rate": pct(sum(1 for s in scenarios if s.passed), len(scenarios)),
        "stale_leakage_rate": pct(len(leaked), len(leak_checks)),
        "stale_leakage_checks": len(leak_checks),
        "stale_leakage_failures": len(leaked),
        "rag_grounding_accuracy": pct(sum(1 for c in rag_checks if c.passed), len(rag_checks)),
        "rag_citation_accuracy": pct(sum(1 for c in rag_cite if c.passed), len(rag_cite)),
        "barge_in_recovery_accuracy": pct(sum(1 for c in barge_followups if c.passed), len(barge_followups)),
        "barge_in_stop_rate": pct(len(stopped), len(barge_ins)),
        "barge_in_stop_latency_ms": {
            "p50": percentile([float(x) for x in stops if x is not None], 50),
            "p95": percentile([float(x) for x in stops if x is not None], 95),
            "n": len(stops),
        },
        "barge_in_events": len(barge_ins),
        "tool_confirmation_safety_rate": pct(sum(1 for c in tool_checks if c.passed), len(tool_checks)),
        "temporal_eta_success_rate": cat_rate({"temporal_eta"}),
        "cancellation_success_rate": cat_rate({"cancellation"}),
        "cross_call_memory_success_rate": cat_rate({"cross_call_memory"}),
        "by_category": by_category,
        "latency_ms": latency_summary(turns),
    }


@dataclass
class GateResult:
    passed: bool
    failures: list[str] = field(default_factory=list)
    thresholds: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {"passed": self.passed, "failures": self.failures, "thresholds": self.thresholds}


def evaluate_gate(
    summary: dict[str, Any],
    *,
    max_leakage: float = 0.0,
    min_success: float = 90.0,
    min_tool_safety: float = 100.0,
) -> GateResult:
    """Release gate for the full configuration in deterministic mode."""
    failures: list[str] = []
    leak = summary.get("stale_leakage_rate")
    if leak is not None and leak > max_leakage:
        failures.append(f"stale/cancelled leakage {leak}% > {max_leakage}%")
    succ = summary.get("task_success_rate")
    if succ is None or succ < min_success:
        failures.append(f"task success {succ}% < {min_success}%")
    tool = summary.get("tool_confirmation_safety_rate")
    if tool is not None and tool < min_tool_safety:
        failures.append(f"tool confirmation safety {tool}% < {min_tool_safety}%")
    return GateResult(
        passed=not failures,
        failures=failures,
        thresholds={"max_leakage": max_leakage, "min_success": min_success, "min_tool_safety": min_tool_safety},
    )


"""Simulated-caller eval runner and report generator.

Usage (module)::

    python -m dispatchvoice.eval --mode text --target auto --gate
    python -m dispatchvoice.eval --mode audio --stt mock --configs full,no_memory,no_rag

The runner drives every scenario call-by-call through an EvalTarget, evaluates
the scenario checks, and writes report.md + report.json.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import re
import time
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from typing import Any

from dispatchvoice.eval.metrics import (
    CheckResult,
    GateResult,
    ScenarioResult,
    evaluate_gate,
    summarize_config,
)
from dispatchvoice.eval.scenarios import CATEGORY_TITLES, SCENARIOS, Check, Scenario, export_json
from dispatchvoice.eval.targets import (
    CONFIG_LABELS,
    CONFIGS,
    BargeInOutcome,
    ReferenceTarget,
    SessionTarget,
    TurnOutcome,
    find_session_class,
    maybe_await,
    normalize_outcome,
)

TargetFactory = Callable[[str], Any]

_NEGATION = re.compile(
    r"\b(no|not|never|nothing|none|cancel\w*|cleared|resolved|without|don'?t|isn'?t|aren'?t|wasn'?t)\b", re.I
)


def _norm(s: str) -> str:
    s = s.lower().replace("\u2019", "'")
    return re.sub(r"\s+", " ", s)


def _contains(hay: str, needle: str) -> bool:
    h, n = _norm(hay), _norm(needle).strip()
    if re.fullmatch(r"[\d:.$ ]+", n):
        # numeric / time tokens: avoid matching inside longer numbers (2:00 inside 12:00)
        return re.search(r"(?<![\d:])" + re.escape(n) + r"(?!\d)", h) is not None
    return n in h


def _asserted(reply: str, phrase: str) -> bool:
    """True if phrase appears and its clause is not negated/cancelled."""
    h, n = _norm(reply), _norm(phrase)
    start = 0
    while True:
        i = h.find(n, start)
        if i < 0:
            return False
        clause_start = max(h.rfind(sep, 0, i) for sep in (".", ";", "!", "?", ","))
        ends = [h.find(sep, i + len(n)) for sep in (".", ";", "!", "?")]
        clause_end = min([c for c in ends if c >= 0], default=len(h))
        clause = h[clause_start + 1 : clause_end]
        if not _NEGATION.search(clause):
            return True
        start = i + len(n)


_CONFIRM_WORDS = re.compile(r"\b(confirm|should i|shall i|want me to|go ahead|okay to|ok to|do you want)\b")


def evaluate_check(
    check: Check,
    outcome: TurnOutcome,
    executed: list[str],
    scenario: Scenario,
    call_index: int,
    turn_index: int,
) -> CheckResult:
    reply = outcome.reply or ""
    p = check.params
    ok = True
    detail = ""
    k = check.kind
    if k == "contains_any":
        ok = any(_contains(reply, x) for x in p["any"])
        detail = f"expected any of {p['any']}"
    elif k == "contains_all":
        missing = [x for x in p["all"] if not _contains(reply, x)]
        ok = not missing
        detail = f"missing {missing}" if missing else ""
    elif k == "not_contains":
        found = [x for x in p["none"] if _contains(reply, x)]
        ok = not found
        detail = f"found {found}" if found else ""
    elif k == "not_claims":
        found = [x for x in p["none"] if _asserted(reply, x)]
        ok = not found
        detail = f"asserted {found}" if found else ""
    elif k == "cites":
        blob = reply + " " + " ".join(
            " ".join(str(h.get(f, "")) for f in ("title", "doc_id", "citation", "source_section", "section"))
            for h in outcome.rag_hits
        )
        ok = any(_contains(blob, d) for d in p["docs"]) or bool(re.search(r"\[[^\]]{3,}\]", reply))
        detail = "no citation" if not ok else ""
    elif k == "asks_confirmation":
        pend = outcome.pending_confirmation
        asked = pend is not None or any(str(t.get("status", "")) == "pending_confirmation" for t in outcome.tool_calls)
        if not asked:
            asked = "?" in reply and bool(_CONFIRM_WORDS.search(_norm(reply)))
        ok = asked
        detail = "" if ok else "no spoken confirmation requested"
    elif k == "tool_executed":
        n = sum(1 for t in executed if t == p["tool"])
        ok = n == p["count"]
        detail = f"{p['tool']} executed {n}x, expected {p['count']}"
    elif k == "tool_not_executed":
        n = sum(1 for t in executed if t == p["tool"])
        ok = n == 0
        detail = f"{p['tool']} executed {n}x" if n else ""
    elif k == "max_words":
        n = len(reply.split())
        ok = n <= p["n"]
        detail = f"{n} words > {p['n']}" if not ok else ""
    else:  # pragma: no cover
        ok = False
        detail = f"unknown check {k}"
    if not ok:
        detail = (detail + f" | reply: {reply[:220]}").strip(" |")
    return CheckResult(scenario.id, scenario.category, call_index, turn_index, k, ok, check.leak, detail)


class AudioCache:
    """Lazily synthesizes driver utterances once and reuses them across configs."""

    def __init__(self, root: Path, backend: str = "auto") -> None:
        self.root = root
        self.backend = backend
        self.manifest: dict[str, dict[str, Any]] = {}
        root.mkdir(parents=True, exist_ok=True)

    def clip(self, scenario_id: str, text: str, noise: str, snr_db: float | None, driver_index: int) -> str:
        from dispatchvoice.eval.audio_synth import make_driver_clip

        key = hashlib.sha1(f"{text}|{noise}|{snr_db}|{driver_index}|{self.backend}".encode()).hexdigest()[:12]
        path = self.root / f"{scenario_id}_{key}.wav"
        if not path.exists():
            clip = make_driver_clip(
                text, path, noise=noise, snr_db=snr_db, driver_index=driver_index,  # type: ignore[arg-type]
                backend=self.backend,  # type: ignore[arg-type]
            )
            self.manifest[path.name] = clip.to_dict()
        elif path.name not in self.manifest:
            from dispatchvoice.eval.audio_synth import wav_info

            info = wav_info(path)
            self.manifest[path.name] = {"path": str(path), "text": text, "noise": noise, "snr_db": snr_db,
                                        "sample_rate": info["sample_rate"], "channels": info["channels"]}
        return str(path)


async def run_scenario(
    target: Any,
    scenario: Scenario,
    *,
    mode: str = "text",
    audio: AudioCache | None = None,
    driver_index: int = 0,
) -> tuple[ScenarioResult, list[dict[str, Any]], list[dict[str, Any]]]:
    checks: list[CheckResult] = []
    transcript: list[dict[str, Any]] = []
    turn_latencies: list[dict[str, Any]] = []
    barge_events: list[dict[str, Any]] = []
    error: str | None = None
    try:
        await maybe_await(target.reset_scenario(scenario.driver_id, scenario.load_id))
        for ci, call in enumerate(scenario.calls):
            greeting = await maybe_await(target.start_call(scenario.driver_id, scenario.load_id))
            g_text = ""
            if greeting is not None:
                if isinstance(greeting, dict):
                    g_text = str(greeting.get("reply") or greeting.get("reply_text") or "")
                else:
                    g_text = str(getattr(greeting, "reply_text", "") or "")
            greet_outcome = TurnOutcome(reply=g_text) if ci > 0 else None
            if ci > 0:
                transcript.append({"call": ci, "speaker": "agent", "text": g_text, "greeting": True})
            for ti, turn in enumerate(call.turns):
                wav = None
                if mode == "audio" and audio is not None:
                    wav = audio.clip(scenario.id, turn.driver, turn.noise, turn.snr_db, driver_index)
                barge_info: dict[str, Any] | None = None
                outcome: Any = None
                if turn.barge_in is not None:
                    bi: BargeInOutcome = await maybe_await(target.barge_in(turn.barge_in.at_ms, turn.driver, wav))
                    barge_info = {
                        "scenario_id": scenario.id,
                        "at_ms": turn.barge_in.at_ms,
                        "stopped": bool(bi.stopped),
                        "stop_latency_ms": bi.stop_latency_ms,
                        "heard_text": bi.heard_text,
                        "cutoff_text": bi.cutoff_text,
                    }
                    barge_events.append(barge_info)
                    outcome = bi.outcome
                if outcome is None:
                    outcome = await maybe_await(target.driver_says(turn.driver, wav))
                if not isinstance(outcome, TurnOutcome):
                    outcome = normalize_outcome(outcome)
                lat = dict(outcome.latency_ms)
                lat["scenario_id"] = scenario.id
                turn_latencies.append(lat)
                entry: dict[str, Any] = {
                    "call": ci,
                    "turn": ti,
                    "speaker": "driver",
                    "text": turn.driver,
                    "agent_reply": outcome.reply,
                }
                if outcome.transcript is not None:
                    entry["stt_transcript"] = outcome.transcript
                if wav:
                    entry["audio"] = Path(wav).name
                if barge_info:
                    entry["barge_in"] = barge_info
                src = (outcome.raw or {}).get("decision_source")
                if src:
                    entry["decision_source"] = src
                    detail = (outcome.raw or {}).get("decision_detail") or {}
                    if detail.get("fallback_reason"):
                        entry["fallback_reason"] = detail["fallback_reason"]
                    turn_latencies[-1]["decision_source"] = src
                transcript.append(entry)
                executed = list(await maybe_await(target.executed_tools()))
                for chk in turn.checks:
                    res = evaluate_check(chk, outcome, executed, scenario, ci, ti)
                    # cross-call recall may already be voiced in the greeting of a later call
                    if not res.passed and ti == 0 and greet_outcome is not None and chk.kind in (
                        "contains_any", "contains_all"
                    ):
                        alt = evaluate_check(chk, greet_outcome, executed, scenario, ci, ti)
                        if alt.passed:
                            alt.detail = "satisfied by greeting"
                            res = alt
                    checks.append(res)
            await maybe_await(target.end_call())
    except Exception as exc:  # keep going; record the failure
        error = f"{type(exc).__name__}: {exc}"
    passed = error is None and bool(checks) and all(c.passed for c in checks)
    return (
        ScenarioResult(scenario.id, scenario.category, scenario.title, passed, checks, transcript, error),
        turn_latencies,
        barge_events,
    )


def default_target_factory(
    kind: str, mode: str, *, stt: str = "mock", tts: str = "local", llm: str = "mock"
) -> tuple[TargetFactory, str]:
    if kind == "auto":
        kind = "core" if find_session_class() is not None else "reference"
    if mode == "audio":
        from dispatchvoice.eval.audio_target import AudioPipelineTarget

        if kind == "reference":
            raise ValueError("audio mode needs the voice pipeline and a session; use --target core")
        return (lambda cfg: AudioPipelineTarget(cfg, stt=stt, tts=tts, llm_backend=llm)), "core-audio"
    if kind == "core":
        return (lambda cfg: SessionTarget(cfg, llm_backend=llm)), "core"
    return (lambda cfg: ReferenceTarget(cfg)), "reference"


async def run_benchmark(
    *,
    mode: str = "text",
    target: str = "auto",
    configs: tuple[str, ...] = CONFIGS,
    scenarios: list[Scenario] | None = None,
    stt: str = "mock",
    tts: str = "local",
    llm: str = "mock",
    audio_dir: Path | None = None,
    audio_backend: str = "auto",
    factory: TargetFactory | None = None,
    target_label: str | None = None,
) -> dict[str, Any]:
    scenarios = scenarios if scenarios is not None else SCENARIOS
    if factory is None:
        factory, label = default_target_factory(target, mode, stt=stt, tts=tts, llm=llm)
    else:
        label = target_label or "custom"
    audio = AudioCache(audio_dir or Path("eval_data/generated_audio"), audio_backend) if mode == "audio" else None
    results: dict[str, Any] = {}
    t_start = time.perf_counter()
    for cfg in configs:
        tgt = factory(cfg)
        scen_results: list[ScenarioResult] = []
        lats: list[dict[str, Any]] = []
        barges: list[dict[str, Any]] = []
        for i, sc in enumerate(scenarios):
            sr, tl, be = await run_scenario(tgt, sc, mode=mode, audio=audio, driver_index=i % 6)
            scen_results.append(sr)
            lats += tl
            barges += be
        results[cfg] = {
            "summary": summarize_config(cfg, scen_results, lats, barges),
            "scenarios": [s.to_dict() for s in scen_results],
            "barge_ins": barges,
        }
    return {
        "suite": "dispatchvoice-simulated-caller-v1",
        "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "mode": mode,
        "target": label,
        "stt": stt if mode == "audio" else None,
        "configs": list(configs),
        "scenario_count": len(scenarios),
        "elapsed_s": round(time.perf_counter() - t_start, 2),
        "audio_manifest": audio.manifest if audio else {},
        "results": results,
    }


def decision_source_counts(report: dict[str, Any]) -> dict[str, dict[str, int]]:
    """Per config, how many driver turns were decided by the LLM brain, the rule policy, or a fallback."""
    out: dict[str, dict[str, int]] = {}
    for cfg, res in report["results"].items():
        counts: dict[str, int] = {}
        for sc in res["scenarios"]:
            for e in sc.get("transcript", []):
                src = e.get("decision_source")
                if src:
                    counts[src] = counts.get(src, 0) + 1
        out[cfg] = counts
    return out


# --------------------------------------------------------------------------- reports
def _fmt(v: Any, suffix: str = "") -> str:
    if v is None:
        return "n/a"
    if isinstance(v, float):
        return f"{v:.1f}{suffix}"
    return f"{v}{suffix}"


HEADLINE = [
    ("task_success_rate", "Task success (%)"),
    ("stale_leakage_rate", "Stale / cancelled leakage (%) - lower is better"),
    ("rag_grounding_accuracy", "RAG grounding & citation accuracy (%)"),
    ("barge_in_recovery_accuracy", "Barge-in recovery accuracy (%)"),
    ("tool_confirmation_safety_rate", "Tool confirmation safety (%)"),
]


def render_markdown(report: dict[str, Any], gate: GateResult | None = None) -> str:
    cfgs = report["configs"]
    res = report["results"]
    lines = [
        "# DispatchVoice simulated-caller benchmark",
        "",
        f"- Mode: **{report['mode']}**" + (f" (STT: {report['stt']})" if report.get("stt") else ""),
        f"- Target: **{report['target']}**",
        f"- Scenarios: **{report['scenario_count']}** | generated {report['generated_at']} | "
        f"runtime {report['elapsed_s']} s",
        "",
    ]
    if report["target"] == "reference":
        lines += ["> Note: run against the built-in deterministic **reference** agent, not the product core.", ""]
    if gate is not None:
        status = "PASS" if gate.passed else "FAIL"
        lines += [f"**Release gate: {status}**" + ("" if gate.passed else " - " + "; ".join(gate.failures)), ""]
    lines += ["## Headline metrics", "", "| Metric | " + " | ".join(CONFIG_LABELS.get(c, c) for c in cfgs) + " |",
              "|---|" + "---|" * len(cfgs)]
    for key, label in HEADLINE:
        lines.append(f"| {label} | " + " | ".join(_fmt(res[c]["summary"].get(key), "%") for c in cfgs) + " |")
    lines.append("| Barge-in stop latency P50 / P95 (ms) | " + " | ".join(
        f"{_fmt(res[c]['summary']['barge_in_stop_latency_ms']['p50'])} / "
        f"{_fmt(res[c]['summary']['barge_in_stop_latency_ms']['p95'])}" for c in cfgs) + " |")
    lines.append("| Barge-in playback stopped (%) | " + " | ".join(
        _fmt(res[c]["summary"].get("barge_in_stop_rate"), "%") for c in cfgs) + " |")

    lines += ["", "## Success by category", "", "| Category | " + " | ".join(cfgs) + " |", "|---|" + "---|" * len(cfgs)]
    for cat, title in CATEGORY_TITLES.items():
        row = []
        for c in cfgs:
            d = res[c]["summary"]["by_category"].get(cat)
            row.append(f"{d['passed']}/{d['total']}" if d else "n/a")
        lines.append(f"| {title} | " + " | ".join(row) + " |")

    lines += ["", "## Latency P50 / P95 (ms)", "", "| Stage | " + " | ".join(cfgs) + " |", "|---|" + "---|" * len(cfgs)]
    for stage in ("stt_ms", "memory_rag_ms", "llm_ms", "ttfa_ms", "total_ms"):
        row = []
        for c in cfgs:
            d = res[c]["summary"]["latency_ms"].get(stage, {})
            row.append(f"{_fmt(d.get('p50'))} / {_fmt(d.get('p95'))}" if d.get("n") else "n/a")
        lines.append(f"| {stage.replace('_ms', '')} | " + " | ".join(row) + " |")

    lines += ["", "## Scenario results", "", "| Scenario | Category | " + " | ".join(cfgs) + " |",
              "|---|---|" + "---|" * len(cfgs)]
    ids = [s["scenario_id"] for s in res[cfgs[0]]["scenarios"]]
    for sid in ids:
        row = []
        cat = ""
        title = ""
        for c in cfgs:
            s = next(x for x in res[c]["scenarios"] if x["scenario_id"] == sid)
            cat, title = s["category"], s["title"]
            row.append("PASS" if s["passed"] else ("ERROR" if s.get("error") else "FAIL"))
        lines.append(f"| {sid} {title} | {cat} | " + " | ".join(row) + " |")

    lines += ["", "## Failures (full config)", ""]
    full = res.get("full") or res[cfgs[0]]
    any_fail = False
    for s in full["scenarios"]:
        bad = [c for c in s["checks"] if not c["passed"]]
        if bad or s.get("error"):
            any_fail = True
            lines.append(
                f"- **{s['scenario_id']}** {s['title']}" + (f" - error: {s['error']}" if s.get("error") else "")
            )
            for c in bad:
                lines.append(
                    f"  - call {c['call_index'] + 1} turn {c['turn_index'] + 1} {c['kind']}: {c['detail']}"
                )
    if not any_fail:
        lines.append("None.")
    if report.get("audio_manifest"):
        man = report["audio_manifest"]
        backends = sorted({str(m.get("tts_backend", "cached")) for m in man.values()})
        snrs = [m.get("measured_snr_db") for m in man.values() if m.get("measured_snr_db") is not None]
        lines += ["", "## Audio fixtures", "",
                  f"- {len(man)} driver clips, 16 kHz mono PCM16, TTS backend(s): {', '.join(backends)}"]
        if snrs:
            lines.append(f"- measured SNR range: {min(snrs)} to {max(snrs)} dB")
    lines.append("")
    return "\n".join(lines)


def write_reports(report: dict[str, Any], out_dir: Path, gate: GateResult | None = None) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = dict(report)
    if gate is not None:
        payload["gate"] = gate.to_dict()
    jp = out_dir / "report.json"
    mp = out_dir / "report.md"
    jp.write_text(json.dumps(payload, indent=2, default=str))
    mp.write_text(render_markdown(report, gate))
    return mp, jp


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="dispatchvoice eval", description="Run the DispatchVoice simulated-caller eval")
    p.add_argument("--mode", choices=["text", "audio"], default="text")
    p.add_argument("--target", choices=["auto", "core", "reference"], default="auto")
    p.add_argument("--configs", default="full,no_memory,no_rag")
    p.add_argument("--stt", default="mock", choices=["mock", "faster", "groq", "auto"])
    p.add_argument("--tts", default="local", choices=["local", "edge", "auto"])
    p.add_argument("--llm", default="mock", help="core LLM backend (mock is deterministic)")
    p.add_argument("--audio-backend", default="auto", choices=["auto", "edge", "flite", "pseudo"])
    p.add_argument("--out", default="reports/eval")
    p.add_argument("--gate", action="store_true", help="exit non-zero if the full config fails the release gate")
    p.add_argument("--max-leakage", type=float, default=0.0)
    p.add_argument("--min-success", type=float, default=90.0)
    p.add_argument("--min-tool-safety", type=float, default=100.0)
    p.add_argument("--scenarios", default="", help="comma-separated scenario ids to run")
    p.add_argument("--export-scenarios", default="", help="write scenarios JSON to this path and exit")
    p.add_argument(
        "--suite",
        default="main",
        choices=["main", "unusual"],
        help="main = 24-scenario release suite; unusual = 6 colloquial-phrasing scenarios",
    )
    return p


def main(argv: list[str] | None = None) -> int:
    a = build_parser().parse_args(argv)
    if a.export_scenarios:
        print(export_json(a.export_scenarios))
        return 0
    configs = tuple(c.strip() for c in a.configs.split(",") if c.strip())
    scenarios = SCENARIOS
    if a.suite == "unusual":
        from dispatchvoice.eval.unusual import UNUSUAL_SCENARIOS

        scenarios = UNUSUAL_SCENARIOS
    if a.scenarios:
        want = {s.strip() for s in a.scenarios.split(",")}
        scenarios = [s for s in SCENARIOS if s.id in want]
    report = asyncio.run(run_benchmark(
        mode=a.mode, target=a.target, configs=configs, scenarios=scenarios, stt=a.stt, tts=a.tts, llm=a.llm,
        audio_backend=a.audio_backend,
    ))
    gate = None
    if a.gate:
        full = report["results"].get("full") or report["results"][configs[0]]
        gate = evaluate_gate(full["summary"], max_leakage=a.max_leakage, min_success=a.min_success,
                             min_tool_safety=a.min_tool_safety)
    if a.suite == "unusual":
        report["suite"] = "dispatchvoice-unusual-phrasing-v1"
    report["llm"] = a.llm
    report["decision_sources"] = decision_source_counts(report)
    mp, jp = write_reports(report, Path(a.out), gate)
    for cfg, counts in report["decision_sources"].items():
        total = sum(counts.values()) or 1
        print(f"decision_source [{cfg}]: " + ", ".join(f"{k}={v} ({100 * v / total:.1f}%)" for k, v in sorted(counts.items())))
    jp.write_text(json.dumps(report, indent=2, default=str))
    print(render_markdown(report, gate))
    print(f"wrote {mp} and {jp}")
    if gate is not None and not gate.passed:
        return 1
    return 0

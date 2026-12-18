"""Unit tests for the DispatchVoice simulated-caller eval harness (reference target)."""

from __future__ import annotations

import asyncio
import json
import shutil
from pathlib import Path

import pytest

from dispatchvoice.eval import audio_synth
from dispatchvoice.eval.metrics import evaluate_gate, percentile, summarize_config
from dispatchvoice.eval.runner import _asserted, _contains, render_markdown, run_benchmark, write_reports
from dispatchvoice.eval.scenarios import SCENARIOS, export_json, scenarios_by_category
from dispatchvoice.eval.targets import ReferenceTarget


# ------------------------------------------------------------------ scenarios
def test_there_are_24_scenarios_in_six_categories():
    assert len(SCENARIOS) == 24
    counts = {k: len(v) for k, v in scenarios_by_category().items()}
    assert counts == {
        "temporal_eta": 5,
        "cancellation": 4,
        "barge_in": 4,
        "rag_grounding": 5,
        "cross_call_memory": 3,
        "tool_safety": 3,
    }
    assert len({s.id for s in SCENARIOS}) == 24


def test_scenarios_have_checks_and_barge_ins():
    for s in SCENARIOS:
        assert any(t.checks for c in s.calls for t in c.turns), s.id
    barge = [t for s in SCENARIOS for c in s.calls for t in c.turns if t.barge_in]
    assert len(barge) == 4
    assert all(700 <= t.barge_in.at_ms <= 900 for t in barge)
    multi_call = [s for s in SCENARIOS if len(s.calls) > 1]
    assert len(multi_call) >= 6


def test_export_json(tmp_path: Path):
    p = export_json(tmp_path / "scenarios.json")
    data = json.loads(p.read_text())
    assert data["scenario_count"] == 24


# ------------------------------------------------------------------ matching helpers
def test_contains_numeric_boundaries():
    assert _contains("ETA 2:00 PM", "2:00")
    assert not _contains("ETA 12:00 PM", "2:00")
    assert _contains("up to $350 per stop", "350")


def test_asserted_ignores_negated_mentions():
    assert not _asserted("No, the detention claim was cancelled.", "detention claim")
    assert _asserted("You have a detention claim on file.", "detention claim")


# ------------------------------------------------------------------ benchmark on reference target
@pytest.fixture(scope="module")
def ref_report():
    return asyncio.run(run_benchmark(mode="text", factory=lambda cfg: ReferenceTarget(cfg), target_label="reference"))


def test_reference_full_passes_all_24(ref_report):
    full = ref_report["results"]["full"]
    failed = [s["scenario_id"] for s in full["scenarios"] if not s["passed"]]
    assert failed == []
    assert full["summary"]["task_success_rate"] == 100.0
    assert full["summary"]["stale_leakage_rate"] == 0.0
    assert full["summary"]["tool_confirmation_safety_rate"] == 100.0


def test_baselines_are_worse_than_full(ref_report):
    res = ref_report["results"]
    full = res["full"]["summary"]
    no_mem = res["no_memory"]["summary"]
    no_rag = res["no_rag"]["summary"]
    assert no_mem["task_success_rate"] < full["task_success_rate"]
    assert no_rag["task_success_rate"] < full["task_success_rate"]
    assert no_mem["stale_leakage_rate"] > 0
    assert no_rag["rag_grounding_accuracy"] < full["rag_grounding_accuracy"]
    assert no_mem["cross_call_memory_success_rate"] < full["cross_call_memory_success_rate"]


def test_metric_calculation_counts():
    from dispatchvoice.eval.metrics import CheckResult, ScenarioResult

    checks = [
        CheckResult("X", "temporal_eta", 0, 0, "not_contains", False, True),
        CheckResult("X", "temporal_eta", 0, 0, "not_contains", True, True),
        CheckResult("X", "temporal_eta", 0, 0, "contains_any", True, False),
    ]
    s = [ScenarioResult("X", "temporal_eta", "t", False, checks)]
    summ = summarize_config("full", s, [{"total_ms": 5.0}, {"total_ms": 9.0}], [])
    assert summ["stale_leakage_rate"] == 50.0
    assert summ["task_success_rate"] == 0.0
    assert summ["latency_ms"]["total_ms"]["p50"] == 5.0
    assert percentile([1, 2, 3, 100], 95) == 100


def test_gate_rules(ref_report):
    full = ref_report["results"]["full"]["summary"]
    assert evaluate_gate(full).passed
    bad = dict(full, stale_leakage_rate=5.0)
    g = evaluate_gate(bad)
    assert not g.passed and "leakage" in g.failures[0]
    low = dict(full, task_success_rate=50.0)
    assert not evaluate_gate(low).passed


def test_markdown_and_json_report(ref_report, tmp_path: Path):
    md = render_markdown(ref_report, evaluate_gate(ref_report["results"]["full"]["summary"]))
    assert "Stale / cancelled leakage" in md
    assert "Release gate: PASS" in md
    assert "ETA-01" in md and "TOOL-03" in md
    mp, jp = write_reports(ref_report, tmp_path)
    assert mp.exists() and json.loads(jp.read_text())["scenario_count"] == 24


def test_cli_gate_exit_code(tmp_path: Path):
    from dispatchvoice.eval.runner import main

    assert main(["--target", "reference", "--gate", "--out", str(tmp_path)]) == 0
    assert (tmp_path / "report.md").exists()


# ------------------------------------------------------------------ audio fixtures
needs_ffmpeg = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")


@needs_ffmpeg
@pytest.mark.parametrize("noise,snr", [("highway", 15.0), ("dock", 10.0)])
def test_noisy_driver_clip_is_16k_mono(tmp_path: Path, noise: str, snr: float):
    out = tmp_path / f"{noise}.wav"
    clip = audio_synth.make_driver_clip(
        "Dispatch, this is Marcus on load 4822, my ETA is now 4:30 PM.", out, noise=noise, snr_db=snr, backend="flite"
    )
    info = audio_synth.wav_info(out)
    assert info["sample_rate"] == 16000
    assert info["channels"] == 1
    assert info["sample_width_bits"] == 16
    assert info["duration_s"] > 1.0
    assert clip.measured_snr_db is not None and abs(clip.measured_snr_db - snr) < 1.0


@needs_ffmpeg
def test_offline_fallback_backend(tmp_path: Path):
    out = tmp_path / "pseudo.wav"
    clip = audio_synth.make_driver_clip("ETA 3 PM", out, noise="cab_idle", backend="pseudo")
    assert clip.tts_backend == "pseudo"
    assert audio_synth.wav_info(out)["sample_rate"] == 16000


@needs_ffmpeg
def test_barge_in_fixture_markers(tmp_path: Path):
    fx = audio_synth.make_barge_in_fixture(
        "Your dock door is 14, and the lumper fee is reimbursed up to 350 dollars.",
        "Hold on, which door?",
        tmp_path,
        barge_in_at_ms=800,
        backend="flite",
    )
    info = audio_synth.wav_info(fx.path)
    assert info["sample_rate"] == 16000 and info["channels"] == 1
    assert fx.barge_in_sample == 12800
    assert abs(fx.driver_onset_ms - 800) < 250
    assert (tmp_path / "bargein_markers.json").exists()

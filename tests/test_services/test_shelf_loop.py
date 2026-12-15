"""Kiểm tra vòng lặp kiểu ROBIT (ADR-017): số đo mới, So sánh (Pareto + đề xuất), Cải thiện (trace + quy lỗi + tuyển cảnh)."""

from __future__ import annotations

import json

from src.agents.rollout_annotator import annotate_with_agent
from src.models.flow import ShelfCurateRequest
from src.services import shelf_eval as se
from tests.test_services.test_flow_jobs import FakeGate1, make, model  # noqa: F401
from tests.test_services.test_shelf_flow import write_manifest

MODELS = {
    "act_fast/030000": model("act_fast", robot="franka_fr3", mtype="act"),
    "smolvla_acc/030000": model("smolvla_acc", robot="franka_fr3", mtype="smolvla"),
}


def _write_rich_results(root, version, split, label, rows):
    d = root / "results" / "shelf" / version / split
    d.mkdir(parents=True, exist_ok=True)
    (d / f"{label}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def test_metrics_compare_and_pareto(make, tmp_path):  # noqa: F811
    (tmp_path / "scripts" / "shelf_eval.py").write_text("")
    svc, _, root = make(models=MODELS)
    svc.gpu_cost_per_hour = 3.6  # $0.001 / GPU-s
    write_manifest(root, version="v1", split="dev", suites=("E01", "E07"), n=2)

    # Expert baseline (không được đề xuất)
    _write_rich_results(root, "v1", "dev", "expert", [
        {"scenario": "E01-dev-0", "first_attempt_success": True, "wall_s": 5.0},
        {"scenario": "E01-dev-1", "first_attempt_success": True, "wall_s": 5.0},
        {"scenario": "E07-dev-0", "first_attempt_success": True, "wall_s": 5.0},
        {"scenario": "E07-dev-1", "first_attempt_success": True, "wall_s": 5.0},
    ])
    (root / "results" / "shelf" / "v1" / "dev" / "expert.meta.json").write_text(json.dumps({"model_id": None, "label": "expert"}))

    # act_fast: nhanh (12 ms), ít VRAM (1.2 GiB), nhưng E07 kém
    _write_rich_results(root, "v1", "dev", "act_fast_030000", [
        {"scenario": "E01-dev-0", "first_attempt_success": True, "infer_ms_mean": 12.0, "infer_ms_p95": 15.0, "vram_peak_gib": 1.2, "wall_s": 4.0},
        {"scenario": "E01-dev-1", "first_attempt_success": True, "infer_ms_mean": 12.0, "infer_ms_p95": 16.0, "vram_peak_gib": 1.2, "wall_s": 4.0},
        {"scenario": "E07-dev-0", "first_attempt_success": False, "stage": "handoff", "reason": "grasp missed", "infer_ms_mean": 12.0, "vram_peak_gib": 1.2, "wall_s": 6.0},
        {"scenario": "E07-dev-1", "first_attempt_success": False, "stage": "handoff", "reason": "skill timed out", "infer_ms_mean": 12.0, "vram_peak_gib": 1.2, "wall_s": 6.0},
    ])
    (root / "results" / "shelf" / "v1" / "dev" / "act_fast_030000.meta.json").write_text(json.dumps({"model_id": "act_fast/030000", "label": "act_fast_030000"}))

    # smolvla_acc: đạt 4/4, chậm hơn (60 ms), VRAM 4.0 GiB
    _write_rich_results(root, "v1", "dev", "smolvla_acc_030000", [
        {"scenario": "E01-dev-0", "first_attempt_success": True, "infer_ms_mean": 60.0, "infer_ms_p95": 70.0, "vram_peak_gib": 4.0, "wall_s": 5.0},
        {"scenario": "E01-dev-1", "first_attempt_success": True, "infer_ms_mean": 60.0, "infer_ms_p95": 72.0, "vram_peak_gib": 4.0, "wall_s": 5.0},
        {"scenario": "E07-dev-0", "first_attempt_success": True, "infer_ms_mean": 60.0, "infer_ms_p95": 70.0, "vram_peak_gib": 4.0, "wall_s": 5.0},
        {"scenario": "E07-dev-1", "first_attempt_success": True, "infer_ms_mean": 60.0, "infer_ms_p95": 75.0, "vram_peak_gib": 4.0, "wall_s": 5.0},
    ])
    (root / "results" / "shelf" / "v1" / "dev" / "smolvla_acc_030000.meta.json").write_text(json.dumps({"model_id": "smolvla_acc/030000", "label": "smolvla_acc_030000"}))

    cmp_success = svc.shelf_compare("v1", "success", 0.5)
    assert cmp_success.recommended == "smolvla_acc/030000"
    by_label = {r.label: r for r in cmp_success.rows}
    assert by_label["expert"].is_baseline is True
    assert by_label["act_fast/030000"].robustness_delta == 1.0  # E01 100% - E07 0%
    assert by_label["smolvla_acc/030000"].cost_per_success_usd == 0.005  # 5.0 s * $0.001/s
    assert by_label["act_fast/030000"].pareto_speed is True
    assert by_label["smolvla_acc/030000"].pareto_speed is True
    assert by_label["smolvla_acc/030000"].config_hash and len(by_label["smolvla_acc/030000"].config_hash) == 12

    assert svc.shelf_compare("v1", "speed", 0.5).recommended == "act_fast/030000"
    assert svc.shelf_compare("v1", "memory", 0.5).recommended == "act_fast/030000"
    assert svc.shelf_compare("v1", "cost", 0.5).recommended == "smolvla_acc/030000"


def test_annotations_trace_and_curate(make, tmp_path, monkeypatch):  # noqa: F811
    (tmp_path / "scripts" / "shelf_eval.py").write_text("")
    svc, jobs, root = make(models=MODELS)
    svc._annotator = annotate_with_agent
    monkeypatch.setenv("OPENAI_API_KEY", "")

    d = root / "benchmarks" / "franka_shelf_pick" / "v1"
    d.mkdir(parents=True, exist_ok=True)
    scs = [
        {"id": "E07-dev-0", "suite": "E07", "split": "dev", "feasible": True, "scope": {"visual": 80.0, "spatial_jitter": 70.0}},
        {"id": "E07-dev-1", "suite": "E07", "split": "dev", "feasible": True, "scope": {"visual": 50.0, "physical": 85.0}},
    ]
    (d / "dev.json").write_text(json.dumps({"split": "dev", "unsupported": [], "scenarios": scs}))

    _write_rich_results(root, "v1", "dev", "act_fast_030000", [
        {"scenario": "E07-dev-0", "suite": "E07", "target": "soup_can", "first_attempt_success": False, "stage": "handoff", "reason": "grasp missed"},
        {"scenario": "E07-dev-1", "suite": "E07", "target": "cracker_box", "first_attempt_success": True},
    ])
    tdir = root / "results" / "shelf" / "v1" / "dev" / "act_fast_030000.traces"
    tdir.mkdir(parents=True, exist_ok=True)
    (tdir / "E07-dev-0.json").write_text(json.dumps({
        "scenario": "E07-dev-0",
        "steps": [
            {"t": 10, "gap": 0.08, "tool_cmd": 0.08, "tip_x": 0.45, "held": None},
            {"t": 40, "gap": 0.01, "tool_cmd": 0.0, "tip_x": 0.48, "held": None},
        ],
    }))

    ann = svc.shelf_annotations("v1", "act_fast/030000", use_agent=True)
    assert ann.total_records == 2 and ann.failed_count == 1
    assert ann.failure_counts == {"grasp_missed": 1}
    a0 = ann.annotations[0]
    assert a0.has_trace is True and a0.mode == "rule"
    assert [e.kind for e in a0.events] == ["gripper_close"]
    assert [p.name for p in a0.phases] == ["approach", "grasp"]

    cur = svc.curate_shelf_failures(ShelfCurateRequest(
        benchmark="v1", scenario_ids=["E07-dev-0"], name="fix_e07", demos=50, submit=True,
    ))
    assert cur.ranges["visual"] == (70.0, 90.0)
    assert cur.ranges["spatial"] == (60.0, 80.0)
    assert cur.job is not None and jobs.jobs[-1]["params"]["seed_range"] == "train"
    assert se.summarize_failures([a0.model_dump()]) == {"grasp_missed": 1}


def test_compare_never_recommends_a_failed_checkpoint():
    """Lượt Không đạt vẫn hiện để so, nhưng không được gắn "Đề xuất"; không còn ứng viên thì nói rõ là chưa đề xuất."""
    from src.services.shelf_eval import compare_runs

    rows = [{"label": "a", "outcome": "fail", "passed": 0, "overall_lo": 0.06, "infer_ms_mean": 80.0, "vram_peak_gib": 1.0},
            {"label": "b", "outcome": "inconclusive", "passed": 0, "overall_lo": 0.02, "infer_ms_mean": 90.0,
             "vram_peak_gib": 1.0}]
    assert compare_runs(rows)["recommended"] == "b"
    out = compare_runs(rows[:1])
    assert out["recommended"] is None and "Không đạt" in out["rule"] and len(out["rows"]) == 1

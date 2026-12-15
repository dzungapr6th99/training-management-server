"""Runner + báo cáo của job đánh giá (spec 003) với sim / policy server giả (`tests/eval_fakes`), không Isaac / GPU."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from src.services.eval_protocol import load_protocol
from src.services.eval_reports import summarize, to_markdown
from src.services.eval_runner import Runner, build_plan

FAKES = Path(__file__).resolve().parents[1] / "eval_fakes"


def make_plan(tmp_path: Path, keep: list[str], episodes: int = 4, sim_extra: list[str] | None = None,
              uses_language: bool = True) -> tuple[dict, Path]:
    p = load_protocol("humanoid_pallet")
    p.levels.screening_episodes = episodes
    out = tmp_path / "report"
    out.mkdir()
    plan = build_plan(
        p, report_id="r1", model_id="m1", checkpoint=str(out / "ckpt"), policy_type="smolvla",
        uses_language=uses_language, level="screening", confirm_suites=None,
        server_cmd=[sys.executable, str(FAKES / "fake_policy_server.py"), "--checkpoint", str(out / "ckpt")],
        sim_cmd=[sys.executable, str(FAKES / "fake_sim.py"), "--task", "pallet", *(sim_extra or [])],
        estimate_hours=1.0, illustrative="test",
    )
    plan["suites"] = [s for s in plan["suites"] if s["name"] in keep]
    plan["retries"] = 2
    return plan, out


def test_runner_writes_each_suite_and_report(tmp_path):
    plan, out = make_plan(tmp_path, ["nominal", "ood_image_brightness", "lang_vi"])
    assert Runner(plan, out).run() == 0
    for name in ("nominal", "ood_image_brightness", "lang_vi"):
        s = json.loads((out / "suites" / f"{name}.json").read_text(encoding="utf-8"))
        assert s["n"] == 4 and s["complete"] and not s["conclusive"]  # 4 < 81
        assert s["wilson95"][0] <= (s["rate"] or 0) <= s["wilson95"][1]
        assert len(s["applied"]) == 4 and s["sim_kind"] == "demo"
    rep = json.loads((out / "report.json").read_text(encoding="utf-8"))
    assert rep["status"] == "complete" and rep["suites_done"] == rep["suites_total"] == 3
    assert any("MINH HỌA" in x for x in rep["labels"]) and any("xấp xỉ 2D" in x for x in rep["labels"])
    # câu lệnh đi qua bộ chèn thật: suite lang_vi tới policy server bằng tiếng Việt
    tasks = [json.loads(x)["task"] for x in (out / "ckpt.infer.jsonl").read_text(encoding="utf-8").splitlines()]
    assert any(t.startswith("đặt ") for t in tasks) and any(t.startswith("put the ") for t in tasks)
    applied = json.loads((out / "suites" / "ood_image_brightness.json").read_text(encoding="utf-8"))["applied"]
    assert all(a["proxy"]["image_brightness"] != 1.0 for a in applied)


def test_skipped_suite_recorded_with_reason(tmp_path):
    plan, out = make_plan(tmp_path, ["nominal", "lang_vi"], episodes=2, uses_language=False)
    assert Runner(plan, out).run() == 0
    s = json.loads((out / "suites" / "lang_vi.json").read_text(encoding="utf-8"))
    assert s["skipped_reason"] and "không nhận câu lệnh" in s["skipped_reason"] and s["n"] == 0
    assert json.loads((out / "report.json").read_text(encoding="utf-8"))["suites_total"] == 1


def test_sim_crash_resumes_from_unfinished_seed(tmp_path):
    plan, out = make_plan(tmp_path, ["nominal"], episodes=4, sim_extra=["--die-after", "2"])
    assert Runner(plan, out).run() == 0
    s = json.loads((out / "suites" / "nominal.json").read_text(encoding="utf-8"))
    assert s["n"] == 4 and sorted(a["seed"] for a in s["applied"]) == [100000, 100001, 100002, 100003]


def test_partial_report_when_suites_missing(tmp_path):
    plan, out = make_plan(tmp_path, ["nominal", "ood_camera_pose"], episodes=2)
    (out / "suites").mkdir()
    (out / "plan.json").write_text(json.dumps(plan), encoding="utf-8")
    (out / "suites" / "nominal.json").write_text(json.dumps(
        {"suite": "nominal", "kind": "nominal", "n": 2, "k": 2, "rate": 1.0, "wilson95": [0.34, 1.0],
         "complete": True, "conclusive": False, "skipped_reason": None}), encoding="utf-8")
    rep = summarize(out, load_protocol("humanoid_pallet"))
    assert rep["status"] == "partial" and rep["suites_done"] == 1 and rep["suites_total"] == 2


# ------------------------------------------------------------------------------------------------ báo cáo
def _suite(name, kind, k, n=20):
    return {"suite": name, "kind": kind, "n": n, "k": k, "rate": k / n, "wilson95": [0.0, 1.0], "complete": True,
            "conclusive": False, "skipped_reason": None}


@pytest.fixture
def report_dir(tmp_path):
    p = load_protocol("humanoid_pallet")
    out = tmp_path / "rep"
    (out / "suites").mkdir(parents=True)
    rows = [_suite("nominal", "nominal", 18), _suite("ood_camera_pose", "ood", 8), _suite("ood_part_mass", "ood", 12),
            _suite("ood_target_shape", "categorical", 5), _suite("lang_vi", "language", 14)]
    plan = {"report_id": "rep", "task_id": p.task_id, "protocol_version": p.version, "model_id": "m",
            "policy_type": "smolvla", "uses_language": True, "level": "screening", "sim_kind": "demo",
            "min_conclusive": 81, "suites": [{"name": r["suite"], "kind": r["kind"]} for r in rows]}
    (out / "plan.json").write_text(json.dumps(plan), encoding="utf-8")
    for r in rows:
        (out / "suites" / f"{r['suite']}.json").write_text(json.dumps(r), encoding="utf-8")
    return out, p


def test_summary_drop_weakest_and_groups(report_dir):
    out, p = report_dir
    rep = summarize(out, p)
    drops = {s["suite"]: s["drop_vs_nominal"] for s in rep["suites"]}
    assert drops["nominal"] == 0 and drops["ood_target_shape"] == pytest.approx(0.65)
    assert [w["suite"] for w in rep["weakest"]] == ["ood_target_shape", "ood_camera_pose", "ood_part_mass", "lang_vi"]
    groups = {g["group"]: g for g in rep["groups"]}
    assert groups["riêng task"]["suites"] == 2 and groups["chung (mọi task)"]["suites"] == 2
    assert groups["riêng task · vật lý"]["mean_rate"] == pytest.approx(0.6) and groups["riêng task"]["detail"] is False
    assert groups["chung · thị giác"]["kind"] == "chung" and groups["chung · thị giác"]["detail"] is True
    assert "chung · thị giác" in groups and "riêng task · vật lý" in groups
    cam = next(s for s in rep["suites"] if s["suite"] == "ood_camera_pose")
    assert cam["common"] is True and cam["group"] == "visual" and cam["where"] == "sim"
    assert any(w["code"] == "data_overlap_ood" for w in rep["warnings"])
    assert any("Suite dưới 81" in x for x in rep["labels"]) and any("sim demo" in x for x in rep["labels"])


def test_markdown_export(report_dir):
    out, p = report_dir
    md = to_markdown(summarize(out, p))
    assert md.startswith("# Báo cáo đánh giá theo nhiễu: m trên humanoid_pallet")
    assert "| `ood_target_shape` |" in md and "chưa đủ lần thử" in md and "Theo nhóm nhiễu" in md
    assert md.count("```mermaid") == 2 and "xychart-beta horizontal" in md  # cột từng nhiễu + cột theo nhóm
    assert "line [90, 90, 90, 90]" in md  # đường suite chuẩn (18/20)
    assert str(out) not in md and ":\\" not in md  # không có đường dẫn máy chủ

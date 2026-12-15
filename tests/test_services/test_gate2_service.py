"""Kết quả cổng 2: đọc file episode + mô tả, tính k/n, Wilson, kết luận theo ngưỡng PRD (success ≥ 80%, p95 ≤ 200 ms)."""

import json

from src.services.gate2_service import Gate2Results, verdict
from src.services.studio_db import StudioPaths


def _write(root, run, model_id, successes, p95=None, ran_at="2026-11-20", episodes_name=None, **meta):
    d = root / "results" / "gate2"
    d.mkdir(parents=True, exist_ok=True)
    name = episodes_name or f"{run}.episodes.jsonl"
    rows = [{"seed": 100000 + i, "success": ok, "cube_to_hand_m": 0.03 if ok else 0.17} for i, ok in enumerate(successes)]
    (d / f"{run}.episodes.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    body = {"schema": "gate2-run-v1", "model_id": model_id, "episodes": name, "device": "Jetson AGX Orin 32 GB",
            "ran_at": ran_at, "infer_ms": {"median": 117.4, "p95": p95} if p95 is not None else None, **meta}
    (d / f"{run}.json").write_text(json.dumps(body), encoding="utf-8")


def test_verdict_thresholds_and_reasons():
    assert verdict(0.92, 0.81, 121.0) == ("pass", [])
    status, why = verdict(0.92, 0.81, None)
    assert status == "warn" and "không ghi độ trễ" in why[0]
    status, why = verdict(0.84, 0.71, 50.0)
    assert status == "warn" and "Wilson" in why[0]
    status, why = verdict(0.0, 0.0, 30.0)
    assert status == "fail" and "dưới ngưỡng 80%" in why[0]
    status, why = verdict(0.96, 0.87, 250.0)
    assert status == "fail" and "vượt 200 ms" in why[0]


def test_reads_runs_newest_first_with_counts_and_wilson(tmp_path):
    _write(tmp_path, "orig", "m/0", [False] * 50, ran_at="2026-11-19")
    _write(tmp_path, "masked", "m_masked/0", [True] * 46 + [False] * 4, p95=121.27, ran_at="2026-11-21T01:11")
    runs = Gate2Results(StudioPaths(data_root=tmp_path)).list_runs()
    assert [r.run_id for r in runs] == ["masked", "orig"]
    m = runs[0]
    assert (m.k, m.n, m.rate) == (46, 50, 0.92) and 0.81 < m.lo < 0.82 and m.verdict == "pass"
    assert m.failed_seeds == [100046, 100047, 100048, 100049] and (m.seed_first, m.seed_last) == (100000, 100049)
    assert m.infer_ms_p95 == 121.27 and m.hand_dist_median_m == 0.03
    o = runs[1]
    assert o.k == 0 and o.verdict == "fail" and o.infer_ms_p95 is None
    assert [r.run_id for r in Gate2Results(StudioPaths(data_root=tmp_path)).list_runs("m/0")] == ["orig"]


def test_reaction_latency_is_the_gate_when_recorded(tmp_path):
    """react_ms (quan sát → chunk sẵn sàng) thay infer_ms làm ngưỡng; bản ghi cũ chỉ có infer_ms vẫn chấm như trước."""
    _write(tmp_path, "fast_model_slow_react", "m/0", [True] * 50, p95=103.0, ran_at="2026-12-05T10:00",
           react_ms={"median": 180.0, "p95": 240.0})
    _write(tmp_path, "both_ok", "m/0", [True] * 50, p95=103.0, ran_at="2026-12-05T09:00",
           react_ms={"median": 110.0, "p95": 130.0})
    slow, ok = Gate2Results(StudioPaths(data_root=tmp_path)).list_runs()
    assert slow.verdict == "fail" and slow.react_ms_p95 == 240.0 and slow.infer_ms_p95 == 103.0
    assert "phản hồi p95 240 ms" in slow.reasons[0]
    assert ok.verdict == "pass" and ok.react_ms_p95 == 130.0


def test_report_parses_both_latency_lines():
    from src.services.gate2_report import parse_latency

    log = (
        "ONNX inference profile=franka_turbovla_std infer_ms=101.50\n"
        "Action chunk profile=franka_turbovla_std@v1 pipelined=false think_ms=1900 react_ms=118.25 moved_steps=0 "
        "stall_ms=1900\n"
        "Action chunk pipelined=false think_ms=40 moved_steps=0 stall_ms=40\n"  # robot-agent cũ: không có react_ms
    )
    infer, react, first = parse_latency(log)
    assert infer == {"franka_turbovla_std": [101.5]}
    assert react == {"franka_turbovla_std": [118.25]} and first == {}


def test_report_keeps_the_first_chunk_of_each_command_apart():
    """The first chunk after `Starting VLA command` (robot still, GPU just woke up) is not judged against the spare-step
    budget; it is kept apart in the third result."""
    from src.services.gate2_report import parse_latency

    def chunk(ms):
        return f"Action chunk profile=t@v1 pipelined=false think_ms=900 react_ms={ms} moved_steps=0 stall_ms=900\n"

    log = ("Starting VLA command\n" "ONNX inference profile=t infer_ms=225.0\n" + chunk(320.0)
           + "ONNX inference profile=t infer_ms=135.0\n" + chunk(140.0)
           + "Starting VLA command\n" "ONNX inference profile=t infer_ms=226.0\n" + chunk(330.0))
    infer, react, first = parse_latency(log)
    assert infer == {"t": [135.0]} and react == {"t": [140.0]} and first == {"t": [320.0, 330.0]}


def test_skips_bad_files_and_episode_path_outside_folder(tmp_path):
    _write(tmp_path, "ok", "m/0", [True] * 10, p95=20.0)
    _write(tmp_path, "escape", "m/0", [True] * 10, episodes_name="../../secret.jsonl")
    d = tmp_path / "results" / "gate2"
    (d / "broken.json").write_text("{not json", encoding="utf-8")
    (d / "other.json").write_text(json.dumps({"schema": "something-else"}), encoding="utf-8")
    assert [r.run_id for r in Gate2Results(StudioPaths(data_root=tmp_path)).list_runs()] == ["ok"]


def test_no_data_root_or_folder_is_empty(tmp_path):
    assert Gate2Results(StudioPaths()).list_runs() == []
    assert Gate2Results(StudioPaths(data_root=tmp_path)).list_runs() == []


def test_latency_budget_follows_the_bundle_plan(tmp_path):
    """ADR-026: ngưỡng = 80% × (H − k) / Hz; H = k → 100 ms; thiếu thông số → 200 ms như cũ."""
    from src.models.latency import latency_budget

    assert latency_budget(30, 16, 8).max_p95_ms == round(0.8 * 8 / 30 * 1000, 1)  # 213,3 ms
    assert latency_budget(25, 100, 10).max_p95_ms == round(0.8 * 90 / 25 * 1000, 1)  # 2880 ms
    no_spare = latency_budget(30, 16, 16)
    assert (no_spare.max_p95_ms, no_spare.basis) == (100.0, "no_spare")
    assert latency_budget(None, 16, 8).max_p95_ms == 200.0 and latency_budget(30, None, 8).basis == "legacy"

    ok = [True] * 30
    _write(tmp_path, "turbo_full", "t/0", ok, p95=150.0, control_hz=30, chunk_size=16, exec_steps=16)
    _write(tmp_path, "turbo_spare", "t/1", ok, p95=150.0, control_hz=30, chunk_size=16, exec_steps=8)
    _write(tmp_path, "old", "t/2", ok, p95=150.0)
    runs = {r.run_id: r for r in Gate2Results(StudioPaths(data_root=tmp_path)).list_runs()}
    full = runs["turbo_full"]
    assert full.verdict == "fail" and full.latency_budget_ms == 100.0 and "chạy hết 16 bước" in full.reasons[0]
    assert runs["turbo_spare"].verdict == "pass" and runs["turbo_spare"].latency_kind == "spare"
    assert runs["old"].verdict == "pass" and runs["old"].latency_budget_ms == 200.0


def test_runs_are_parsed_once_and_reread_when_a_file_changes(tmp_path):
    """Workflow và /api/reviews đọc mọi lượt cho từng checkpoint: parse mỗi lượt một lần, file đổi thì đọc lại."""
    import os

    _write(tmp_path, "r1", "m/0", [True] * 9 + [False])
    g = Gate2Results(StudioPaths(data_root=tmp_path))
    parsed = []
    real = g._read
    g._read = lambda p: parsed.append(p.name) or real(p)
    assert g.list_runs()[0].k == 9 and g.list_runs("m/0")[0].k == 9
    assert parsed == ["r1.json"]
    _write(tmp_path, "r1", "m/0", [True] * 10)  # cùng tên, nội dung mới
    ep = tmp_path / "results" / "gate2" / "r1.episodes.jsonl"
    os.utime(ep, ns=(ep.stat().st_atime_ns, ep.stat().st_mtime_ns + 1_000_000))
    assert g.list_runs()[0].k == 10 and parsed == ["r1.json", "r1.json"]

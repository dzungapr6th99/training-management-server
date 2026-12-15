"""Xếp job của tác vụ shelfpicking_local_data (spec 008): bộ kịch bản, screening, chạy thêm, sinh dataset, đọc kết quả.
Không cần Isaac hay GPU: hàng đợi, kho model và cổng 1 là bản giả (như test_flow_jobs)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.models.shelf_local import (
    ShelfLocalBenchmarkRequest,
    ShelfLocalExtendRequest,
    ShelfLocalGenerateRequest,
    ShelfLocalScreeningRequest,
)
from src.models.training import StudioConflictError, StudioInvalidError
from src.services import shelf_local_jobs as slj
from src.services.shelf_local_jobs import ShelfLocalJobs
from tests.test_services.test_flow_jobs import FakeGate1, make, model  # noqa: F401  (fixture `make`)

MODELS = {"act_local/030000": model("act_local", robot="franka_fr3"), "act_orca/015000": model("act_orca")}
RANGES = {"visual": [25, 75], "spatial": [25, 75], "geometry": [25, 75], "physical": [25, 75]}


FIXTURE_FRANKA = Path(__file__).resolve().parents[1] / "fixtures" / "robot-resource" / "franka_fr3" / "embodiment.yaml"


@pytest.fixture(autouse=True)
def _franka_embodiment(monkeypatch):
    """robot-resource/ không còn trong git: dùng bản chép từ HF trong tests/fixtures."""
    monkeypatch.setattr(slj, "FRANKA_EMBODIMENT", FIXTURE_FRANKA)


@pytest.fixture
def local(make, tmp_path):  # noqa: F811
    for s in ("shelf_local_sim.py", "shelf_local_eval.py", "shelf_local_pipeline.py"):
        (tmp_path / "scripts" / s).write_text("")
    flow, jobs, root = make(models=MODELS)
    return ShelfLocalJobs(flow), jobs, root


def write_bench(root, version="v1", split="dev", suites=("E01", "E07"), n=3):
    d = root / "benchmarks" / "shelfpicking_local_data" / version / split
    (d / "scenes").mkdir(parents=True, exist_ok=True)
    (d / "manifest.json").write_text(json.dumps({"map": "local-map-v1", "fc_version": "fc-v1", "suites": list(suites)}))
    for s in suites:
        (d / "scenes" / f"{s}.jsonl").write_text("".join(
            json.dumps({"id": f"{s}-{split}-{i}", "suite": s, "slot": i, "feasible": True, "scope": {}}) + "\n"
            for i in range(n)))
    return d


def test_benchmark_job_and_no_overwrite(local):
    svc, jobs, root = local
    out = svc.submit_benchmark(ShelfLocalBenchmarkRequest(version="v1", per_suite=20, suites=["E01", "E07"]))
    cmd = jobs.jobs[0]["cmd"]
    assert jobs.jobs[0]["type"] == "shelflocal" and "--mode" in cmd and cmd[cmd.index("--mode") + 1] == "scenarios"
    assert cmd[cmd.index("--until-feasible") + 1] == "20" and cmd[cmd.index("--suites") + 1] == "E01,E07"
    assert out.result == "benchmarks/shelfpicking_local_data/v1/dev"
    write_bench(root)
    with pytest.raises(StudioConflictError):
        svc.submit_benchmark(ShelfLocalBenchmarkRequest(version="v1"))
    with pytest.raises(StudioInvalidError, match="E03"):
        svc.submit_benchmark(ShelfLocalBenchmarkRequest(version="v2", suites=["E03"]))
    b = svc.list_benchmarks()
    assert b[0].version == "v1" and b[0].feasible_by_suite == {"E01": 3, "E07": 3}


def test_screening_writes_run_with_merge_key_and_checks_model(local):
    svc, jobs, root = local
    with pytest.raises(LookupError):
        svc.submit_screening(ShelfLocalScreeningRequest(version="v1", suites=["E01"]))
    write_bench(root)
    with pytest.raises(StudioInvalidError, match="split dev"):
        svc.submit_screening(ShelfLocalScreeningRequest(version="v1", split="test", suites=["E01"]))
    with pytest.raises(StudioInvalidError, match="Franka"):
        svc.submit_screening(ShelfLocalScreeningRequest(version="v1", model_id="act_orca/015000", suites=["E01"]))
    svc.submit_screening(ShelfLocalScreeningRequest(version="v1", model_id="act_local/030000", suites=["E01", "E07"],
                                                    trials_per_suite=3))
    cmd = jobs.jobs[0]["cmd"]
    assert cmd[cmd.index("--suites") + 1] == "E01:3,E07:3" and "--checkpoint" in cmd
    assert Path(cmd[cmd.index("--checkpoint") + 1]).is_absolute()  # policy_server coi đường tương đối là repo HF
    runs = svc.list_runs("v1", "dev", "act_local/030000")
    assert len(runs) == 1 and runs[0].kind == "screening" and runs[0].threshold == 0.8
    assert runs[0].sim_version == "local-map-v1+fc-v1+sim2+id-domain-v2"


def _finish_run(root, label, run, rows):
    d = root / "results" / "shelfpicking_local_data" / "v1" / "dev" / label / "runs"
    (d / f"{run.run_id}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))


def test_jetson_check_replays_the_noise_check_trials_on_the_jetson(make, tmp_path):  # noqa: F811
    from tests.test_services.test_flow_jobs import JETSON

    for s in ("shelf_local_sim.py", "shelf_local_eval.py", "shelf_local_pipeline.py"):
        (tmp_path / "scripts" / s).write_text("")
    flow, jobs, root = make(models=MODELS)
    with pytest.raises(StudioInvalidError, match="bỏ qua"):  # máy không có Jetson
        ShelfLocalJobs(flow).submit_jetson("act_local/030000")
    flow, jobs, root = make(models=MODELS, device=JETSON)
    svc = ShelfLocalJobs(flow)
    write_bench(root, n=4)
    with pytest.raises(StudioConflictError, match="chưa có Noise Check"):
        svc.submit_jetson("act_local/030000")
    svc.submit_screening(ShelfLocalScreeningRequest(version="v1", model_id="act_local/030000", suites=["E01", "E07"],
                                                    trials_per_suite=3))
    run = svc.list_runs("v1", "dev", "act_local/030000")[0]
    row = {"stage": "placed", "fc": {}, "scope": {}, "part": "id"}
    _finish_run(root, run.label, run, [
        {**row, "scenario": "E01-dev-0", "suite": "E01", "success": True},
        {**row, "scenario": "E01-dev-1", "suite": "E01", "success": True},
        {**row, "scenario": "E07-dev-0", "suite": "E07", "success": True},
        {**row, "scenario": "E07-dev-3", "suite": "E07", "success": False, "part": "ood"},  # ngoài khoảng: không chạy lại
        {**row, "scenario": "F01:E01-dev-2", "suite": "F01", "success": True},  # suite lỗi cố ý: không chạy lại
    ])
    out = svc.submit_jetson("act_local/030000", 20)
    job = jobs.jobs[-1]
    assert job["type"] == "gate2" and job["params"]["models"] == {"model": "act_local/030000"}
    plan = json.loads(Path(job["cmd"][-1]).read_text(encoding="utf-8"))
    export, deploy, sim, report = (s["cmd"] for s in plan["steps"])
    assert export[export.index("--robot-id") + 1] == "franka_fr3"
    assert export[export.index("--sim-namespace") + 1] == "franka_sim"
    assert Path(export[export.index("--embodiment") + 1]).name == "embodiment.yaml"
    assert "--force" in deploy and deploy[deploy.index("--host") + 1] == "10.0.0.5"
    assert sim[sim.index("--agent-url") + 1] == "http://j/api/vla" and "--checkpoint" not in sim
    assert sim[sim.index("--agent-version") + 1] == export[export.index("--version") + 1]
    trials = json.loads(Path(sim[sim.index("--trial-plan") + 1]).read_text(encoding="utf-8"))
    assert [t["id"] for t in trials] == ["E01-dev-0", "E01-dev-1", "E07-dev-0"]
    assert sim[sim.index("--suites") + 1] == "E01:2,E07:1"
    results = Path(sim[sim.index("--results") + 1])
    assert "gate2" in results.parts and "runs" not in results.parts  # không gộp vào kết quả Noise Check
    assert plan["steps"][2]["env"]["ROS_RCLPY_PATH"].endswith("rclpy")
    assert Path(report[1]).name == "gate2_report.py" and out.result.startswith("results/gate2/act_local-030000__")


def test_jetson_check_is_blocked_when_noise_check_failed(make, tmp_path):  # noqa: F811
    from tests.test_services.test_flow_jobs import JETSON

    for s in ("shelf_local_sim.py", "shelf_local_eval.py", "shelf_local_pipeline.py"):
        (tmp_path / "scripts" / s).write_text("")
    flow, jobs, root = make(models=MODELS, device=JETSON)
    svc = ShelfLocalJobs(flow)
    write_bench(root, n=10)
    svc.submit_screening(ShelfLocalScreeningRequest(version="v1", model_id="act_local/030000", suites=["E01"],
                                                    trials_per_suite=10))
    run = svc.list_runs("v1", "dev", "act_local/030000")[0]
    _finish_run(root, run.label, run, [{"scenario": f"E01-dev-{i}", "suite": "E01", "success": i == 0, "stage": "placed",
                                         "fc": {}, "scope": {}, "part": "id"} for i in range(10)])
    with pytest.raises(StudioConflictError, match="Noise Check \\(Dev\\) không đạt"):
        svc.submit_jetson("act_local/030000")
    assert all(j["type"] != "gate2" for j in jobs.jobs)


def test_extend_requires_same_key_and_pools(local):
    svc, jobs, root = local
    write_bench(root)
    with pytest.raises(StudioConflictError, match="chưa có lượt screening"):
        svc.submit_extend(ShelfLocalExtendRequest(version="v1", suites={"E01": 2}))
    svc.submit_screening(ShelfLocalScreeningRequest(version="v1", suites=["E01"], trials_per_suite=2))
    run = svc.list_runs("v1", "dev", None)[0]
    _finish_run(root, "expert", run, [
        {"scenario": "E01-dev-0", "suite": "E01", "success": True, "stage": "placed", "fc": {}, "scope": {}},
        {"scenario": "E01-dev-1", "suite": "E01", "success": False, "stage": "placed", "fc": {"FC02": True}, "scope": {}}])
    with pytest.raises(StudioConflictError, match="khác khóa"):
        svc.submit_extend(ShelfLocalExtendRequest(version="v1", threshold=0.7, suites={"E01": 1}))
    with pytest.raises(StudioConflictError, match="trần"):
        svc.submit_extend(ShelfLocalExtendRequest(version="v1", suites={"E01": 99}))
    svc.submit_extend(ShelfLocalExtendRequest(version="v1", suites={"E01": 1}))
    cmd = jobs.jobs[-1]["cmd"]
    used = json.loads(open(cmd[cmd.index("--skip-used") + 1], encoding="utf-8").read())
    assert used == ["E01-dev-0", "E01-dev-1"] and cmd[cmd.index("--suites") + 1] == "E01:1"
    res = svc.results("v1", "dev", None, 0.8)
    e01 = next(s for s in res.suites if s.suite == "E01")
    assert (e01.k, e01.n) == (1, 2) and e01.fc["FC02"].count == 1


def test_generate_dataset_job(local):
    svc, jobs, root = local
    out = svc.submit_generate(ShelfLocalGenerateRequest(name="v1", demos=50, ranges=RANGES))
    p = jobs.jobs[0]["params"]
    assert jobs.jobs[0]["type"] == "generate" and p["task_id"] == "shelfpicking_local_data" and p["seed_base"] == 0
    assert out.result == "datasets/lerobot/shelf_local_v1" and "--shelves" in jobs.jobs[0]["cmd"]
    with pytest.raises(StudioInvalidError, match="phạm vi"):
        svc.submit_generate(ShelfLocalGenerateRequest(name="v2", demos=5, ranges={**RANGES, "visual": [0, 100]}))
    (root / "datasets" / "lerobot" / "shelf_local_v3").mkdir(parents=True)
    with pytest.raises(StudioConflictError):
        svc.submit_generate(ShelfLocalGenerateRequest(name="v3", demos=5, ranges=RANGES))


def test_final_test_rules_and_once_per_checkpoint(local):
    from src.models.shelf_local import ShelfLocalFinalTestRequest

    svc, jobs, root = local
    write_bench(root, split="dev")
    write_bench(root, split="test", n=2)
    req = dict(version="v1", model_id="act_local/030000", threshold=0.8, confirmations=[True, True, True])
    with pytest.raises(StudioInvalidError, match="ba xác nhận"):
        svc.submit_final_test(ShelfLocalFinalTestRequest(**{**req, "confirmations": [True, False, True]}), None)
    with pytest.raises(StudioInvalidError, match="chưa có lượt screening"):
        svc.submit_final_test(ShelfLocalFinalTestRequest(**req), None)
    svc.submit_screening(ShelfLocalScreeningRequest(version="v1", model_id="act_local/030000", suites=["E01"],
                                                    trials_per_suite=2))
    run = svc.list_runs("v1", "dev", "act_local/030000")[0]
    _finish_run(root, "act_local_030000", run, [
        {"scenario": "E01-dev-0", "suite": "E01", "success": True, "stage": "placed", "fc": {}, "scope": {}},
        {"scenario": "E01-dev-1", "suite": "E01", "success": True, "stage": "placed", "fc": {}, "scope": {}}])
    # 2/2: Cảnh báo (khoảng Wilson còn chạm ngưỡng) nên Final Test cần lý do
    with pytest.raises(StudioInvalidError, match="ngưỡng"):
        svc.submit_final_test(ShelfLocalFinalTestRequest(**{**req, "threshold": 0.7}), None)
    with pytest.raises(StudioInvalidError, match="lý do"):
        svc.submit_final_test(ShelfLocalFinalTestRequest(**req), None)
    out = svc.submit_final_test(ShelfLocalFinalTestRequest(**req, reason="chấp nhận rủi ro, đo thêm ở vòng sau"), "a@b")
    cmd = jobs.jobs[-1]["cmd"]
    assert cmd[cmd.index("--split") + 1] == "test"
    assert cmd[cmd.index("--suites") + 1] == "E01:2,E07:2,F01:2,F02:2,F03:2,F04:2,P01:2,P02:2"  # + fault injection, tư thế vật trên E01
    ft = svc.final_test("v1", "act_local/030000")
    assert ft.freeze["open_dev_suites"] == ["E01"] and len(ft.freeze["manifest_sha256"]) == 64 and out.id
    with pytest.raises(StudioConflictError, match="không chạy lại"):  # kể cả khi job lần một chưa xong / lỗi
        svc.submit_final_test(ShelfLocalFinalTestRequest(**req, reason="chạy lại lần nữa cho chắc chắn"), None)
    svc.retire_benchmark("v1", "a@b")
    with pytest.raises(StudioConflictError, match="phát triển"):
        svc.submit_final_test(ShelfLocalFinalTestRequest(**{**req, "model_id": "act_local/030000"}), None)
    with pytest.raises(StudioInvalidError, match="split dev"):
        svc.submit_screening(ShelfLocalScreeningRequest(version="v1", split="test", suites=["E01"]))


def _ready_for_final(svc, root):
    write_bench(root, split="dev")
    write_bench(root, split="test", n=2)
    svc.submit_screening(ShelfLocalScreeningRequest(version="v1", model_id="act_local/030000", suites=["E01"],
                                                    trials_per_suite=1))
    run = svc.list_runs("v1", "dev", "act_local/030000")[0]
    _finish_run(root, "act_local_030000", run, [
        {"scenario": "E01-dev-0", "suite": "E01", "success": True, "stage": "placed", "fc": {}, "scope": {}}])
    return dict(version="v1", model_id="act_local/030000", threshold=0.8, confirmations=[True, True, True],
                reason="kiểm tra cuối của checkpoint đã chọn")


def _job_row(svc, job_id, status):
    with svc.paths.session() as con:
        con.execute("INSERT OR REPLACE INTO job (id, type, name, status, command, params, gpu, created) "
                    "VALUES (?, 'shelflocal', 'final', ?, '[]', '{}', 1, 't')", (job_id, status))


def test_final_test_submit_failure_writes_no_freeze(local, tmp_path):
    """Xếp job lỗi (vd thiếu script eval) thì không đóng băng: sửa môi trường xong chạy lại được."""
    from src.models.shelf_local import ShelfLocalFinalTestRequest

    svc, jobs, root = local
    req = _ready_for_final(svc, root)
    (tmp_path / "scripts" / "shelf_local_eval.py").unlink()
    with pytest.raises(StudioInvalidError, match="shelf_local_eval.py"):
        svc.submit_final_test(ShelfLocalFinalTestRequest(**req), None)
    assert svc.final_test("v1", "act_local/030000") is None
    (tmp_path / "scripts" / "shelf_local_eval.py").write_text("")
    out = svc.submit_final_test(ShelfLocalFinalTestRequest(**req), None)
    ft = svc.final_test("v1", "act_local/030000")
    assert ft.freeze["job_id"] == out.id and ft.job_id == out.id


def test_final_test_status_and_rerun_only_when_nothing_recorded(local):
    """Trang đọc trạng thái job của lần Final Test; job dừng mà chưa ghi trial nào thì chạy lại được, có trial thì không."""
    from src.models.shelf_local import ShelfLocalFinalTestRequest

    svc, jobs, root = local
    req = _ready_for_final(svc, root)
    first = svc.submit_final_test(ShelfLocalFinalTestRequest(**req), None)
    _job_row(svc, first.id, "running")
    ft = svc.final_test("v1", "act_local/030000")
    assert (ft.job_status, ft.trials, ft.can_rerun) == ("running", 0, False)
    with pytest.raises(StudioConflictError, match="đang chờ / chạy"):
        svc.submit_final_test(ShelfLocalFinalTestRequest(**req), None)
    _job_row(svc, first.id, "cancelled")
    ft = svc.final_test("v1", "act_local/030000")
    assert (ft.job_status, ft.trials, ft.can_rerun) == ("cancelled", 0, True)
    second = svc.submit_final_test(ShelfLocalFinalTestRequest(**req), None)
    ft = svc.final_test("v1", "act_local/030000")
    assert ft.job_id == second.id and ft.freeze["replaces_job_id"] == first.id
    _job_row(svc, second.id, "failed")
    test_runs = root / "results" / "shelfpicking_local_data" / "v1" / "test" / "act_local_030000" / "runs"
    run_id = next(p.stem for p in test_runs.glob("*-final.json") if json.loads(p.read_text())["job_id"] == second.id)
    (test_runs / f"{run_id}.jsonl").write_text(json.dumps(
        {"scenario": "E01-test-0", "suite": "E01", "success": False, "stage": "handoff", "fc": {}, "scope": {}}) + "\n")
    ft = svc.final_test("v1", "act_local/030000")
    assert (ft.job_status, ft.trials, ft.can_rerun) == ("failed", 1, False)  # đã xem dữ liệu giữ riêng: không chạy lại
    with pytest.raises(StudioConflictError, match="không chạy lại"):
        svc.submit_final_test(ShelfLocalFinalTestRequest(**req), None)


def test_final_test_blocked_when_noise_check_dev_fails(local):
    """Như /shelf/final-test (ADR-017): còn suite Không đạt ở dev thì không dùng bộ giữ riêng."""
    from src.models.shelf_local import ShelfLocalFinalTestRequest

    svc, jobs, root = local
    write_bench(root, split="dev")
    write_bench(root, split="test", n=2)
    svc.submit_screening(ShelfLocalScreeningRequest(version="v1", model_id="act_local/030000", suites=["E01"],
                                                    trials_per_suite=2))
    run = svc.list_runs("v1", "dev", "act_local/030000")[0]
    _finish_run(root, "act_local_030000", run, [
        {"scenario": f"E01-dev-{i}", "suite": "E01", "success": False, "stage": "handoff", "fc": {}, "scope": {}}
        for i in range(2)])
    req = dict(version="v1", model_id="act_local/030000", threshold=0.8, confirmations=[True, True, True],
               reason="muốn thử kiểm tra cuối dù dev chưa đạt")
    with pytest.raises(StudioConflictError, match="Noise Check"):
        svc.submit_final_test(ShelfLocalFinalTestRequest(**req), None)
    assert svc.final_test("v1", "act_local/030000") is None


def test_list_runs_tolerates_null_short(local):
    """Lượt cũ / số minh hoạ có thể ghi "short": null: liệt kê vẫn được (short = {})."""
    svc, jobs, root = local
    write_bench(root, split="dev")
    svc.submit_screening(ShelfLocalScreeningRequest(version="v1", model_id="act_local/030000", suites=["E01"],
                                                    trials_per_suite=2))
    run_file = next((root / "results" / "shelfpicking_local_data" / "v1" / "dev").rglob("*-screening.json"))
    data = json.loads(run_file.read_text(encoding="utf-8"))
    run_file.write_text(json.dumps({**data, "short": None}), encoding="utf-8")
    assert svc.list_runs("v1", "dev", None)[0].short == {}


def test_fault_suites_replay_e01_scenes_and_need_checkpoint(local):
    """F01–F04 (fault injection như dev): chạy lại kịch bản E01 qua PerturbProxy, mã có tiền tố, chỉ với checkpoint."""
    svc, jobs, root = local
    write_bench(root, split="dev")
    with pytest.raises(StudioInvalidError, match="checkpoint"):
        svc.submit_screening(ShelfLocalScreeningRequest(version="v1", model_id=None, suites=["F01"], trials_per_suite=2))
    svc.submit_screening(ShelfLocalScreeningRequest(version="v1", model_id="act_local/030000", suites=["E01", "F01"],
                                                    trials_per_suite=2))
    cmd = jobs.jobs[-1]["cmd"]
    assert cmd[cmd.index("--suites") + 1] == "E01:2,F01:2"
    run = svc.list_runs("v1", "dev", "act_local/030000")[0]
    _finish_run(root, "act_local_030000", run, [
        {"scenario": "E01-dev-0", "suite": "E01", "success": True, "stage": "placed", "fc": {}, "scope": {}},
        {"scenario": "F01:E01-dev-0", "suite": "F01", "success": False, "stage": "handoff", "fc": {"FC08": True},
         "scope": {}}])
    res = svc.results("v1", "dev", "act_local/030000", 0.8)
    by = {s.suite: s for s in res.suites}
    assert (by["E01"].k, by["E01"].n) == (1, 1) and (by["F01"].k, by["F01"].n) == (0, 1)  # không đè nhau khi gộp
    # chạy thêm F01: kịch bản E01-dev-0 đã dùng cho F01 nên bỏ qua, E01-dev-0 của E01 không ảnh hưởng
    svc.submit_extend(ShelfLocalExtendRequest(version="v1", model_id="act_local/030000", suites={"F01": 1}))
    used = json.loads(Path(jobs.jobs[-1]["cmd"][jobs.jobs[-1]["cmd"].index("--skip-used") + 1]).read_text())
    assert "F01:E01-dev-0" in used and "E01-dev-1" not in used


def test_default_screening_with_checkpoint_includes_faults_and_final_test_runs_them(local):
    from src.models.shelf_local import ShelfLocalFinalTestRequest

    svc, jobs, root = local
    write_bench(root, split="dev")
    write_bench(root, split="test", n=2)
    svc.submit_screening(ShelfLocalScreeningRequest(version="v1", model_id="act_local/030000", trials_per_suite=1))
    cmd = jobs.jobs[-1]["cmd"]
    assert all(f"{f}:1" in cmd[cmd.index("--suites") + 1] for f in ("F01", "F02", "F03", "F04"))
    run = svc.list_runs("v1", "dev", "act_local/030000")[0]
    _finish_run(root, "act_local_030000", run, [
        {"scenario": "E01-dev-0", "suite": "E01", "success": True, "stage": "placed", "fc": {}, "scope": {}}])
    svc.submit_final_test(ShelfLocalFinalTestRequest(version="v1", model_id="act_local/030000", threshold=0.8,
                                                     confirmations=[True, True, True],
                                                     reason="chạy kiểm tra cuối có fault injection"), None)
    cmd = jobs.jobs[-1]["cmd"]
    assert cmd[cmd.index("--split") + 1] == "test"
    assert all(f"{f}:2" in cmd[cmd.index("--suites") + 1] for f in ("F01", "F02", "F03", "F04"))


def test_screening_supports_classic_bt_and_hybrid_bt_baselines(local):
    svc, jobs, root = local
    write_bench(root)
    for baseline in ("classic_bt", "hybrid_bt"):
        svc.submit_screening(ShelfLocalScreeningRequest(version="v1", model_id=baseline, suites=["E01", "E07"],
                                                        trials_per_suite=2))
        cmd = jobs.jobs[-1]["cmd"]
        assert "--checkpoint" not in cmd
        assert cmd[cmd.index("--baseline") + 1] == baseline
        runs = svc.list_runs("v1", "dev", baseline)
        assert len(runs) == 1 and runs[0].label == baseline and runs[0].model_id == baseline


def test_baseline_suites_b01_b02_replay_e01_scenes(local):
    svc, jobs, root = local
    write_bench(root)
    svc.submit_screening(ShelfLocalScreeningRequest(version="v1", suites=["B01", "B02"], trials_per_suite=2))
    cmd = jobs.jobs[-1]["cmd"]
    assert cmd[cmd.index("--suites") + 1] == "B01:2,B02:2"
    used = json.loads(Path(cmd[cmd.index("--skip-used") + 1]).read_text())
    assert used == []


def test_compare_includes_baselines_and_computes_deltas(local):
    svc, jobs, root = local
    write_bench(root, n=2)
    for mid, trials in (
        ("classic_bt", [
            {"scenario": "E01-dev-0", "suite": "E01", "success": False, "first_attempt_success": False,
             "dragged": True, "stage": "placed", "fc": {"FC06": True}, "scope": {}},
            {"scenario": "E01-dev-1", "suite": "E01", "success": True, "first_attempt_success": True,
             "time_to_place_s": 5.0, "stage": "placed", "fc": {}, "scope": {}}]),
        ("hybrid_bt", [
            {"scenario": "E01-dev-0", "suite": "E01", "success": True, "first_attempt_success": True,
             "time_to_place_s": 6.0, "stage": "placed", "fc": {}, "scope": {}},
            {"scenario": "E01-dev-1", "suite": "E01", "success": False, "first_attempt_success": False,
             "handoff": True, "stage": "handoff", "fc": {}, "scope": {}}]),
        ("act_local/030000", [
            {"scenario": "E01-dev-0", "suite": "E01", "success": True, "first_attempt_success": True,
             "time_to_place_s": 4.0, "stage": "placed", "fc": {}, "scope": {}},
            {"scenario": "E01-dev-1", "suite": "E01", "success": True, "first_attempt_success": True,
             "time_to_place_s": 4.0, "stage": "placed", "fc": {}, "scope": {}}]),
    ):
        svc.submit_screening(ShelfLocalScreeningRequest(version="v1", model_id=mid, suites=["E01"], trials_per_suite=2))
        run = svc.list_runs("v1", "dev", mid)[0]
        _finish_run(root, run.label, run, trials)
    cmp_out = svc.compare("v1", 0.8, "accuracy")
    by = {r.model_id: r for r in cmp_out.rows}
    assert by["classic_bt"].is_baseline and by["classic_bt"].vs_classic_bt is None
    assert by["hybrid_bt"].is_baseline and by["hybrid_bt"].vs_hybrid_bt is None
    vla = by["act_local/030000"]
    assert not vla.is_baseline
    assert vla.vs_classic_bt["nominal_rate"] == pytest.approx(0.5)
    assert vla.vs_classic_bt["overall_rate"] == pytest.approx(0.5)
    assert vla.vs_hybrid_bt["nominal_rate"] == pytest.approx(0.5)


# ------------------------------------------------------------------ spec 009: nhiễu lúc đánh giá (không sinh lại dữ liệu)
BAND = {"visual": [30, 70], "spatial": [30, 70], "physical": [30, 70]}


def _finish_noisy(root, run, rows):
    d = root / "results" / "shelfpicking_local_data" / run.version / run.split / run.label / "runs"
    (d / f"{run.run_id}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))


def test_screening_adds_noise_to_saved_layouts_and_pools_ood_apart(local, monkeypatch):
    svc, jobs, root = local
    monkeypatch.setattr(svc, "_train_ranges", lambda m: BAND)
    write_bench(root, suites=("E01", "E07"), n=3)
    svc.submit_screening(ShelfLocalScreeningRequest(version="v1", model_id="act_local/030000", suites=["E01", "E07"],
                                                    trials_per_suite=2, ood_trials_per_suite=2))
    cmd = jobs.jobs[0]["cmd"]
    assert cmd[cmd.index("--suites") + 1] == "E01:2,E07:4"
    trials = json.loads(Path(cmd[cmd.index("--trial-plan") + 1]).read_text())
    ood = [t for t in trials if t["part"] == "ood"]
    assert len(ood) == 2 and all(15 <= t["scope"]["visual"] < 25 or 75 < t["scope"]["visual"] <= 85 for t in ood)
    run = svc.list_runs("v1", "dev", "act_local/030000")[0]
    assert run.suites == {"E01": 2, "E07": 2} and run.out_suites == {"E07": 2}
    _finish_noisy(root, run, [{"scenario": t["id"], "suite": t["suite"], "split": "dev", "part": t["part"],
                               "success": t["part"] == "id", "stage": "placed", "fc": {}, "scope": t["scope"]}
                              for t in trials])
    res = svc.results("v1", "dev", "act_local/030000", 0.8)
    assert {s.suite: (s.k, s.n) for s in res.suites if s.n} == {"E01": (2, 2), "E07": (2, 2)}
    assert [(s.suite, s.k, s.n) for s in res.out_suites] == [("E07", 0, 2)] and res.out_outcome.state in ("weak", "needs_more")
    # chạy tiếp: không lặp lại trial đã chạy (mỗi suite, phần, bố cục một lần)
    svc.submit_screening(ShelfLocalScreeningRequest(version="v1", model_id="act_local/030000", suites=["E07"],
                                                    trials_per_suite=3))
    again = json.loads(Path(jobs.jobs[-1]["cmd"][jobs.jobs[-1]["cmd"].index("--trial-plan") + 1]).read_text())
    assert not {t["id"] for t in again} & {t["id"] for t in trials}


def test_expert_without_train_range_replays_saved_scenes(local):
    svc, jobs, root = local
    write_bench(root)
    svc.submit_screening(ShelfLocalScreeningRequest(version="v1", suites=["E07"], trials_per_suite=2,
                                                    ood_trials_per_suite=5))
    assert "--trial-plan" not in jobs.jobs[0]["cmd"]


def test_final_with_train_range_runs_in_range_and_held_out(local, monkeypatch):
    from src.models.shelf_local import ShelfLocalFinalTestRequest
    from src.services import shelf_local as sl

    svc, jobs, root = local
    req = _ready_for_final(svc, root)
    monkeypatch.setattr(svc, "_train_ranges", lambda m: BAND)
    gap = {"visual": 8.0, "physical": 3.0, "spatial": 5.0}
    monkeypatch.setattr(svc, "_train_gap", lambda m: gap)
    svc.submit_final_test(ShelfLocalFinalTestRequest(**req), None)
    cmd = jobs.jobs[-1]["cmd"]
    trials = json.loads(Path(cmd[cmd.index("--trial-plan") + 1]).read_text())
    held = [t for t in trials if t["part"] == "heldout"]
    assert held and all(t["scope"]["visual"] < 10 or t["scope"]["visual"] > 90 for t in held)
    fin = next(r for r in svc.list_runs("v1", "test", "act_local/030000") if r.kind == "final")
    assert fin.out_suites == {"E07": 4} and fin.suites["E01"] == 4  # cả 4 bố cục test (vị trí chuẩn) dùng chung

    inside = [t for t in trials if t["part"] == "id"]
    assert inside and all(18 <= t["scope"]["visual"] <= 82 for t in inside)
    assert all(13 <= t["scope"]["physical"] <= 87 for t in inside)
    assert all(sl.scene_part(t, BAND, gap) == "id" for t in inside)
    assert all(sl.scene_part(t, BAND, gap) == "out" for t in held)
    metadata = root / "results" / sl.TASK / "v1" / "test" / fin.label / "runs" / f"{fin.run_id}.json"
    assert json.loads(metadata.read_text())["train_gap"] == gap


@pytest.mark.parametrize(("mtype", "script", "family_flag", "provider"), [
    ("turbovla", "export_turbovla_bundle.py", False, None),  # exporter riêng, tự chọn CUDA
    ("smolvla", "export_bundle.py", True, "cuda"),  # TensorRT hết RAM trên Orin
    ("act", "export_bundle.py", True, None),  # robot-agent tự chọn (TensorRT)
])
def test_jetson_check_exports_each_family_with_its_exporter_and_runtime(  # noqa: F811
        make, tmp_path, mtype, script, family_flag, provider):  # noqa: F811
    from tests.test_services.test_flow_jobs import JETSON

    for s in ("shelf_local_sim.py", "shelf_local_eval.py", "shelf_local_pipeline.py", "export_turbovla_bundle.py"):
        (tmp_path / "scripts" / s).write_text("")
    mid = f"{mtype}_local/015000"
    flow, jobs, root = make(models={mid: model(f"{mtype}_local", robot="franka_fr3", mtype=mtype)}, device=JETSON)
    svc = ShelfLocalJobs(flow)
    write_bench(root, n=2)
    svc.submit_screening(ShelfLocalScreeningRequest(version="v1", model_id=mid, suites=["E01"], trials_per_suite=2))
    run = svc.list_runs("v1", "dev", mid)[0]
    _finish_run(root, run.label, run, [{"scenario": f"E01-dev-{i}", "suite": "E01", "success": True, "stage": "placed",
                                         "fc": {}, "scope": {}, "part": "id"} for i in range(2)])
    svc.submit_jetson(mid)
    plan = json.loads(Path(jobs.jobs[-1]["cmd"][-1]).read_text(encoding="utf-8"))
    export = plan["steps"][0]["cmd"]
    assert Path(export[2]).name == script
    assert ("--family" in export) is family_flag
    assert (export[export.index("--provider") + 1] if "--provider" in export else None) == provider

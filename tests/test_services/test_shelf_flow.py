"""Shelf picking qua hàng đợi (Đánh giá, Final Test): lệnh job, luật cam kết trước Final Test, đọc kết quả. Không cần
Isaac hay GPU: hàng đợi, kho model và cổng 1 là bản giả (như test_flow_jobs)."""

from __future__ import annotations

import json

import pytest

from src.models.flow import ShelfBenchmarkRequest, ShelfEvalRequest, ShelfFinalTestRequest
from src.models.training import StudioConflictError, StudioInvalidError
from tests.test_services.test_flow_jobs import FakeGate1, make, model  # noqa: F401  (fixture `make`)

SHELF = {"act_shelf/030000": model("act_shelf", robot="franka_fr3"), "act_orca/015000": model("act_orca")}
OK3 = [True, True, True]


def write_manifest(root, version="v1", split="dev", suites=("E01", "E07"), n=2):
    d = root / "benchmarks" / "franka_shelf_pick" / version
    d.mkdir(parents=True, exist_ok=True)
    scs = [{"id": f"{s}-{split}-{i}", "suite": s, "split": split, "feasible": True, "scope": {}}
           for s in suites for i in range(n)]
    (d / f"{split}.json").write_text(json.dumps({"split": split, "unsupported": ["E03"], "scenarios": scs}))
    return d


def write_results(root, version, split, label, wins):
    d = root / "results" / "shelf" / version / split
    d.mkdir(parents=True, exist_ok=True)
    (d / f"{label}.jsonl").write_text("".join(json.dumps({"scenario": sid, "first_attempt_success": ok}) + "\n"
                                              for sid, ok in wins.items()))


@pytest.fixture
def shelf(make, tmp_path):  # noqa: F811
    (tmp_path / "scripts" / "shelf_eval.py").write_text("")
    svc, jobs, root = make(models=SHELF)
    return svc, jobs, root


def test_benchmark_job_uses_its_own_seed_band_and_never_overwrites(shelf):
    svc, jobs, root = shelf
    r = svc.submit_shelf_benchmark(ShelfBenchmarkRequest(version="v2", split="test", per_suite=81))
    cmd = jobs.jobs[0]["cmd"]
    assert jobs.jobs[0]["type"] == "shelfbench" and cmd[cmd.index("--seed") + 1] == "110000"
    assert r.result == "benchmarks/franka_shelf_pick/v2/test.json"
    write_manifest(root, "v2", "dev")
    with pytest.raises(StudioConflictError):
        svc.submit_shelf_benchmark(ShelfBenchmarkRequest(version="v2", split="dev"))


def test_eval_job_for_a_checkpoint_or_the_expert(shelf):
    svc, jobs, root = shelf
    write_manifest(root)
    svc.submit_shelf_eval(ShelfEvalRequest(benchmark="v1", model_id="act_shelf/030000"))
    cmd = jobs.jobs[0]["cmd"]
    assert jobs.jobs[0]["type"] == "shelfeval" and cmd[cmd.index("--split") + 1] == "dev" and "--checkpoint" in cmd
    assert jobs.jobs[0]["params"]["result"] == "results/shelf/v1/dev/act_shelf_030000.jsonl"
    svc.submit_shelf_eval(ShelfEvalRequest(benchmark="v1"))
    assert "--checkpoint" not in jobs.jobs[1]["cmd"] and jobs.jobs[1]["params"]["label"] == "expert"
    with pytest.raises(StudioInvalidError, match="Franka"):
        svc.submit_shelf_eval(ShelfEvalRequest(benchmark="v1", model_id="act_orca/015000"))
    with pytest.raises(LookupError):
        svc.submit_shelf_eval(ShelfEvalRequest(benchmark="v9"))


def test_final_test_rules(shelf):
    svc, jobs, root = shelf
    write_manifest(root, split="dev")
    write_manifest(root, split="test")
    req = dict(benchmark="v1", model_id="act_shelf/030000", threshold=80, confirmations=OK3)
    with pytest.raises(StudioInvalidError, match="ba xác nhận"):
        svc.submit_final_test(ShelfFinalTestRequest(**{**req, "confirmations": [True, True, False]}), None)
    with pytest.raises(StudioInvalidError, match="chưa có lượt Đánh giá"):
        svc.submit_final_test(ShelfFinalTestRequest(**req), None)
    write_results(root, "v1", "dev", "act_shelf_030000", {"E01-dev-0": True, "E01-dev-1": False,
                                                          "E07-dev-0": True, "E07-dev-1": True})
    with pytest.raises(StudioInvalidError, match="lý do"):  # E01 1/2: chưa Đạt
        svc.submit_final_test(ShelfFinalTestRequest(**req), None)
    out = svc.submit_final_test(ShelfFinalTestRequest(**req, reason="chấp nhận rủi ro ở cảnh chuẩn, đo thêm sau"), "a@b")
    job = jobs.jobs[-1]
    assert job["params"]["split"] == "test" and job["params"]["final"] and out.result.endswith("test/act_shelf_030000.jsonl")
    freeze = json.loads((root / "results" / "shelf" / "v1" / "freezes.jsonl").read_text(encoding="utf-8").splitlines()[0])
    assert freeze["user"] == "a@b" and freeze["open_dev_suites"] == ["E01", "E07"] and len(freeze["manifest_sha256"]) == 64
    with pytest.raises(StudioConflictError, match="đã có Final Test"):
        svc.submit_final_test(ShelfFinalTestRequest(**req, reason="lần nữa cho chắc chắn hơn"), None)
    svc.retire_benchmark("v1", "a@b")
    with pytest.raises(StudioConflictError, match="development evidence"):
        svc.submit_final_test(ShelfFinalTestRequest(**{**req, "model_id": "act_shelf/030000"}, reason="x" * 20), None)


def test_summaries_use_the_frozen_threshold_on_test(shelf):
    svc, _, root = shelf
    write_manifest(root, split="dev")
    write_manifest(root, split="test")
    write_results(root, "v1", "dev", "expert", {f"{s}-dev-{i}": True for s in ("E01", "E07") for i in range(2)})
    write_results(root, "v1", "test", "act_shelf_030000", {"E01-test-0": True})
    (root / "results" / "shelf" / "v1" / "freezes.jsonl").write_text(
        json.dumps({"model_id": "act_shelf/030000", "threshold": 50}) + "\n")
    expert = svc.shelf_evals(None, 0.8)
    assert [(s.split, s.label, s.records) for s in expert] == [("dev", "expert", 4)]
    test = [s for s in svc.shelf_evals("act_shelf/030000", 0.8) if s.split == "test"][0]
    assert test.final and test.threshold == 0.5 and test.frozen["threshold"] == 50
    by = {x.suite: x.state for x in test.suites}
    assert by["E01"] == "incomplete" and by["E03"] == "unsupported" and test.outcome == "inconclusive"
    assert [b.version for b in svc.shelf_benchmarks()] == ["v1"]


def test_status_lists_runs_with_their_real_model_id(shelf):
    svc, _, root = shelf
    write_manifest(root, split="dev")
    svc.submit_shelf_eval(ShelfEvalRequest(benchmark="v1", model_id="act_shelf/030000"))
    write_results(root, "v1", "dev", "act_shelf_030000", {"E01-dev-0": True})
    st = svc.shelf_status()
    assert [(e.model_id, e.split, e.records) for e in st.evaluated] == [("act_shelf/030000", "dev", 1)]
    assert [b.version for b in st.benchmarks] == ["v1"] and st.frozen == []

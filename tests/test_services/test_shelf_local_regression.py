"""Bảng điểm checkpoint mới so với checkpoint cũ của tác vụ shelfpicking_local_data (spec 008, US8): chênh SR theo điểm phần
trăm mỗi suite, rõ / chưa chắc theo khoảng Wilson, checkpoint cũ mặc định là checkpoint cha."""

from __future__ import annotations

import json

import pytest

from src.models.training import StudioInvalidError
from src.services import shelf_local as sl
from src.services.shelf_local_jobs import ShelfLocalJobs
from tests.test_services.test_flow_jobs import make, model  # noqa: F401  (fixture `make`)
from tests.test_services.test_shelf_local_jobs import write_bench

NO_FC = {k: False for k in sl.FC_KEYS}


def res(**suites):
    out = []
    for name, (k, n) in suites.items():
        lo, hi = sl.wilson(k, n)
        out.append({"suite": name, "k": k, "n": n, "rate": k / n, "lo": lo, "hi": hi, "top_fc": None,
                    "state": sl.classify_suite(k, n, n, 0.8)})
    return {"suites": out}


def test_change_needs_non_overlapping_intervals_to_be_clear():
    a, b = res(E01=(4, 20))["suites"][0], res(E01=(17, 20))["suites"][0]
    assert sl.change(a, b) == "better" and sl.change(b, a) == "worse"
    c = res(E01=(12, 20))["suites"][0]
    assert sl.change(b, c) == "slightly_worse" and sl.change(c, b) == "slightly_better" and sl.change(c, c) == "same"


def test_rows_give_sr_delta_in_points_and_missing_side():
    rows = sl.regression(res(E04=(4, 20), E08=(16, 20), E07=(14, 20)), res(E04=(37, 40), E08=(9, 20), C1=(17, 20)))
    by = {r["suite"]: r for r in rows}
    assert by["E04"]["delta_pp"] == 72.5 and by["E04"]["change"] == "better"
    assert by["E08"]["delta_pp"] == -35.0 and by["E08"]["change"] == "slightly_worse"  # khoảng còn chồng
    assert by["E07"]["cand"] is None and by["E07"]["change"] == "missing" and by["C1"]["base"] is None
    assert [r["suite"] for r in rows] == ["E04", "E07", "E08", "C1"]  # thứ tự suite cố định


# ------------------------------------------------------------------------------------------------ service + file
def write_run(root, label, run_id, trials, parent=None):
    d = root / "results" / sl.TASK / "v1" / "dev" / label / "runs"
    d.mkdir(parents=True, exist_ok=True)
    suites = {}
    for t in trials:
        suites[t["suite"]] = suites.get(t["suite"], 0) + 1
    run = {"run_id": run_id, "kind": "screening", "task": sl.TASK, "label": label, "version": "v1", "split": "dev",
           "sim_version": f"local-map-v1+fc-v1+sim2+{sl.TRIAL_RULE_VERSION}", "threshold": 0.8, "suites": suites, "status": "done",
           "started": run_id, "illustrative": True, "parent_model_id": parent}
    (d / f"{run_id}.json").write_text(json.dumps(run))
    (d / f"{run_id}.jsonl").write_text("".join(json.dumps(t) + "\n" for t in trials))


def trials(suite, k, n):
    return [{"scenario": f"{suite}-dev-{i}", "suite": suite, "split": "dev", "success": i < k, "stage": "placed",
             "scope": {}, "fc": NO_FC} for i in range(n)]


@pytest.fixture
def svc(make, tmp_path):  # noqa: F811
    for s in ("shelf_local_sim.py", "shelf_local_eval.py", "shelf_local_pipeline.py"):
        (tmp_path / "scripts" / s).write_text("")
    flow, _, root = make(models={})
    write_bench(root, suites=("E04", "E08"), n=20)
    write_run(root, "demo_v1_020000", "r1", trials("E04", 4, 20) + trials("E08", 16, 20))
    write_run(root, "demo_v2_020000", "r2", trials("E04", 17, 20) + trials("E08", 7, 20), parent="demo_v1/020000")
    return ShelfLocalJobs(flow)


def test_service_defaults_base_to_parent_and_counts_shared_scenarios(svc):
    out = svc.regression("v1", "dev", None, "demo_v2/020000", 0.8)
    assert out.base_model_id == "demo_v1/020000" and out.illustrative and out.shared_scenarios == 40
    assert [(r.suite, r.delta_pp) for r in out.rows] == [("E04", 65.0), ("E08", -45.0)]
    with pytest.raises(StudioInvalidError, match="checkpoint cha"):
        svc.regression("v1", "dev", None, "demo_v1/020000", 0.8)
    with pytest.raises(StudioInvalidError):
        svc.regression("v1", "dev", "demo_v1/020000", "demo_v1/020000", 0.8)

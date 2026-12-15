"""E01 uses checkpoint-relative training DR on saved, feasible validation layouts."""
import json

from src.models.shelf_local import ShelfLocalScreeningRequest
from src.services import shelf_local as sl
from tests.test_services.test_flow_jobs import make  # noqa: F401
from tests.test_services.test_shelf_local_pool import _layout
from tests.test_services.test_shelf_local_validation import svc  # noqa: F401


def test_e01_samples_off_center_training_ranges_deterministically():
    split = "dev"
    ranges = {"visual": [20, 40], "physical": [60, 80], "spatial": [45, 55]}
    layouts = [_layout(i, "E02", split, spatial_jitter=45 + i / 2, spatial_behind=50) for i in range(20)]
    layouts += [_layout(20, "E02", split, spatial_jitter=90, spatial_behind=50)]
    used = {f"id:E01:E02-{split}-0"}
    excluded = {layouts[1]["seed"]}
    args = (used, ranges, None, {"E01": 100}, {"E01": 5}, split, excluded)
    plan = sl.plan_noisy(layouts, *args)
    assert plan == sl.plan_noisy(list(reversed(layouts)), *args)
    assert plan["take"] == {"E01": 18} and plan["short"] == {"E01": 18}
    assert plan["take_out"] == {} and plan["short_out"] == {"E01": 0}
    assert plan["seed_overlap"] == 1
    by_id = {x["id"]: x for x in layouts}
    for trial in plan["trials"]:
        assert trial["suite"] == "E01" and trial["part"] == "id"
        assert sl.scene_part(trial, ranges) == "id"
        assert 20 <= trial["scope"]["visual"] <= 40
        assert 60 <= trial["scope"]["physical"] <= 80
        assert trial["scope"]["spatial_jitter"] == by_id[trial["layout"]]["scope"]["spatial_jitter"]
        assert trial["seed"] not in excluded and trial["id"] not in used
    assert len({x["scope"]["visual"] for x in plan["trials"]}) > 10


def test_e01_can_use_spatial_layouts_when_training_excludes_50():
    ranges = {"visual": [45, 55], "physical": [45, 55], "spatial": [30, 40]}
    scene = _layout(1, "C1", spatial_jitter=32, spatial_behind=38)
    plan = sl.plan_noisy([scene, _layout(2, "E01")], set(), ranges, None, {"E01": 2}, None, "dev")
    assert plan["take"] == {"E01": 1} and plan["short"] == {"E01": 1}
    trial = plan["trials"][0]
    assert trial["layout"] == scene["id"] and trial["items"] == scene["items"]
    assert trial["scope"]["spatial_jitter"] == 32 and trial["scope"]["spatial_behind"] == 38


def test_e01_fixed_training_ranges_remain_fixed():
    ranges = {"visual": [50, 50], "physical": [50, 50], "spatial": [50, 50]}
    plan = sl.plan_noisy([_layout(1, "E01")], set(), ranges, None, {"E01": 1}, None, "dev")
    assert plan["take"] == {"E01": 1}
    assert plan["trials"][0]["scope"]["visual"] == 50
    assert plan["trials"][0]["scope"]["physical"] == 50


def test_e01_reports_shortage_instead_of_using_out_of_range_nominal_layout():
    ranges = {"visual": [20, 40], "spatial": [20, 40]}
    plan = sl.plan_noisy([_layout(1, "E01")], set(), ranges, None, {"E01": 10}, None, "dev")
    assert plan["take"] == {} and plan["short"] == {"E01": 0} and not plan["trials"]


def test_screening_e01_uses_checkpoint_filter_not_dataset_default(svc, monkeypatch):  # noqa: F811
    service, _, flow, root = svc
    ranges = {"visual": [20, 40], "physical": [60, 80], "spatial": [45, 55]}
    monkeypatch.setattr(service, "_train_job_params", lambda _: {"filter": {"ranges": ranges}})
    monkeypatch.setattr(flow, "_train_ranges", lambda _: {"visual": [10, 90]})
    service.submit_screening(ShelfLocalScreeningRequest(
        version="v2", model_id="act_local/030000", trials_per_suite=10, suites=["E01"]))
    run_file = next((root / "results" / sl.TASK / "v2" / "dev").glob("*/runs/*-screening.json"))
    run = json.loads(run_file.read_text())
    assert run["train_ranges"] == ranges and run["suites"] == {"E01": 10}
    trials = json.loads((run_file.parent / f"{run['run_id']}.trials.used.json").read_text())
    assert len(trials) == 10
    assert all(t["suite"] == "E01" and sl.scene_part(t, ranges) == "id" for t in trials)
    assert all(20 <= t["scope"]["visual"] <= 40 and 60 <= t["scope"]["physical"] <= 80 for t in trials)

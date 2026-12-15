"""DR extensions vary a saved layout meaningfully, without relaxing each suite's ID/OOD rules."""
import json
from itertools import combinations
from pathlib import Path

import pytest
from pydantic import ValidationError

from src.config import Settings
from src.models.shelf_local import ShelfLocalExtendRequest, ShelfLocalScreeningRequest
from src.models.training import StudioConflictError
from src.services import shelf_local as sl
from tests.test_services.test_flow_jobs import make  # noqa: F401
from tests.test_services.test_shelf_local_jobs import local  # noqa: F401
from tests.test_services.test_shelf_local_pool import _layout
from tests.test_services.test_shelf_local_trial_rule import _checkpoint_layouts

RANGES = {"visual": [40, 60], "physical": [40, 60], "spatial": [40, 60]}
GAP = {group: 5 for group in RANGES}


def _extend(layout, suite="E01", part="id", count=3, ranges=None, delta=5):
    bounds = ranges or RANGES
    want = {suite: 1} if part == "id" else {}
    outside = {suite: 1} if part != "id" else None
    initial = sl.plan_noisy([layout], set(), bounds, GAP, want, outside, "dev")["trials"]
    assert len(initial) == 1
    want = {suite: count} if part == "id" else {}
    outside = {suite: count} if part != "id" else None
    plan = sl.plan_noisy([layout], {row["id"] for row in initial}, bounds, GAP, want, outside, "dev",
                         resample=True, used_trials=initial, min_dr_delta=delta)
    return initial, plan


def _separated(rows, keys, minimum):
    for left, right in combinations(rows, 2):
        distance = max(abs(left["scope"][key] - right["scope"][key]) for key in keys)
        assert distance + 1e-9 >= minimum


def test_same_layout_can_supply_distinct_id_dr_with_pairwise_separation():
    layout = _layout(0, "E01")
    initial, plan = _extend(layout, count=4)
    assert plan["take"] == {"E01": 4} and not plan["short"]
    rows = initial + plan["trials"]
    assert len({row["id"] for row in rows}) == 5
    _separated(rows, ("visual", "physical"), 5)
    for row in rows:
        assert row["layout"] == layout["id"] and row["items"] == layout["items"]
        assert row["seed"] == layout["seed"] and sl.scene_part(row, RANGES, GAP) == "id"
    _, repeated = _extend(layout, count=4)
    assert repeated == plan


@pytest.mark.parametrize(("suite", "axis", "layout_scope"), [
    ("E07", "visual", {}), ("E08", "physical", {}),
    ("C2", "visual", {"spatial_jitter": 50, "spatial_behind": 80}),
])
def test_ood_extensions_separate_the_suite_factor_and_keep_other_groups_id(suite, axis, layout_scope):
    layout = _layout(0, suite, **layout_scope)
    initial, plan = _extend(layout, suite=suite, part="ood", count=3)
    assert plan["take_out"] == {suite: 3}
    rows = initial + plan["trials"]
    _separated(rows, (axis,), 5)
    for row in rows:
        assert 15 <= row["scope"][axis] < 35 or 65 < row["scope"][axis] <= 85
        background = "physical" if axis == "visual" else "visual"
        assert 40 <= row["scope"][background] <= 60
        assert row["items"] == layout["items"] and row["scope"].get("spatial_behind") == layout["scope"].get("spatial_behind")
        assert sl.scene_part(row, RANGES, GAP) == "out"


def test_background_changes_do_not_count_as_new_brightness_tests():
    bounds = {**RANGES, "visual": [50, 50], "physical": [20, 80]}
    _, plan = _extend(_layout(0, "E07"), suite="E07", ranges=bounds)
    assert not plan["trials"] and plan["short"] == {"E07": 0}


def test_narrow_ranges_report_shortage_instead_of_accepting_near_duplicates():
    bounds = {"visual": [49, 51], "physical": [49, 51], "spatial": [40, 60]}
    _, plan = _extend(_layout(0, "E01"), ranges=bounds)
    assert not plan["trials"] and plan["short"] == {"E01": 0}


def test_spatial_only_suite_requires_another_verified_layout():
    _, plan = _extend(_layout(0, "E02", spatial_jitter=80, spatial_behind=50), suite="E02", part="ood")
    assert not plan["trials"] and plan["short_out"] == {"E02": 0}


def test_draw_indices_do_not_make_duplicate_quantized_dr_count_twice():
    bounds = {"visual": [40, 40.1], "physical": [50, 50], "spatial": [40, 60]}
    initial, plan = _extend(_layout(0, "E07"), suite="E07", ranges=bounds, delta=0.1)
    assert plan["take"] == {"E07": 1} and plan["short"] == {"E07": 1}
    assert {row["scope"]["visual"] for row in initial + plan["trials"]} == {40, 40.1}


def test_missing_recorded_dr_does_not_allow_unverifiable_resampling():
    layout = _layout(0, "E01")
    identifier = "id:E01:E01-dev-0:dr:unknown"
    plan = sl.plan_noisy([layout], {identifier}, RANGES, GAP, {"E01": 2}, None, "dev", resample=True)
    assert not plan["trials"] and plan["short"] == {"E01": 0}


def test_final_test_does_not_enable_layout_repetition():
    layout = _layout(0, "E01", "test")
    first = sl.plan_noisy([layout], set(), RANGES, GAP, {"E01": 1}, None, "test")["trials"]
    plan = sl.plan_noisy([layout], {first[0]["id"]}, RANGES, GAP, {"E01": 5}, None, "test",
                         resample=True, used_trials=first)
    assert not plan["trials"] and plan["short"] == {"E01": 0}


def test_configured_distance_is_validated_without_a_ui_setting(monkeypatch):
    monkeypatch.setenv("STUDIO_EVAL_MIN_DR_DELTA", "8")
    assert Settings(_env_file=None).studio_eval_min_dr_delta == 8
    monkeypatch.setenv("STUDIO_EVAL_MIN_DR_DELTA", "0")
    with pytest.raises(ValidationError):
        Settings(_env_file=None)


def test_queued_extensions_reserve_distinct_dr_and_keep_their_original_plans(local, monkeypatch):  # noqa: F811
    service, jobs, _ = _checkpoint_layouts(local, monkeypatch)
    # Generation slots are not the available number of new DR configurations.
    monkeypatch.setattr(service, "_slots_left", lambda _: {suite: 0 for suite in sl.SUITE_ORDER})
    service.submit_screening(ShelfLocalScreeningRequest(
        version="v1", model_id="act_local/030000", suites=["E01"], trials_per_suite=1))
    original = json.loads(Path(jobs.jobs[-1]["cmd"][jobs.jobs[-1]["cmd"].index("--trial-plan") + 1]).read_text())
    plans = []
    paths = []
    for _ in range(2):
        service.submit_extend(ShelfLocalExtendRequest(version="v1", model_id="act_local/030000", suites={"E01": 3}))
        command = jobs.jobs[-1]["cmd"]
        path = Path(command[command.index("--trial-plan") + 1])
        paths.append(path)
        plans.append(json.loads(path.read_text()))
    assert paths[0] != paths[1]
    assert json.loads(paths[0].read_text()) == plans[0]
    all_trials = original + plans[0] + plans[1]
    assert len({row["id"] for row in all_trials}) == 7
    _separated(all_trials, ("visual", "physical"), 5)


def test_pending_trials_also_count_towards_the_existing_cap(local, monkeypatch):  # noqa: F811
    service, jobs, _ = _checkpoint_layouts(local, monkeypatch)
    monkeypatch.setattr(sl, "CAP_TRIALS", 3)
    service.submit_screening(ShelfLocalScreeningRequest(
        version="v1", model_id="act_local/030000", suites=["E01"], trials_per_suite=1))
    with pytest.raises(StudioConflictError, match="vượt trần"):
        service.submit_extend(ShelfLocalExtendRequest(version="v1", model_id="act_local/030000", suites={"E01": 3}))
    assert len(jobs.jobs) == 1


def test_environment_distance_reaches_the_actual_planner(local, monkeypatch):  # noqa: F811
    service, jobs, _ = _checkpoint_layouts(local, monkeypatch)
    service.min_dr_delta = 12
    service.submit_screening(ShelfLocalScreeningRequest(
        version="v1", model_id="act_local/030000", suites=["E01"], trials_per_suite=1))
    first_command = jobs.jobs[-1]["cmd"]
    first = json.loads(Path(first_command[first_command.index("--trial-plan") + 1]).read_text())
    service.submit_extend(ShelfLocalExtendRequest(version="v1", model_id="act_local/030000", suites={"E01": 2}))
    command = jobs.jobs[-1]["cmd"]
    second = json.loads(Path(command[command.index("--trial-plan") + 1]).read_text())
    _separated(first + second, ("visual", "physical"), 12)


def test_original_trial_id_cannot_recount_a_recorded_identical_dr_variant():
    layout = _layout(0, "E07")
    first = sl.noisy_trial(layout, "E07", "id", RANGES, GAP)
    recorded = {**first, "id": first["id"] + ":dr:existing", "dr_sample": 1}
    plan = sl.plan_noisy([layout], {recorded["id"]}, RANGES, GAP, {"E07": 1}, None, "dev",
                         used_trials=[recorded])
    assert not plan["trials"] and plan["short"] == {"E07": 0}

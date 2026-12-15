"""Final Test ID covers the complete allowed [10 + gap, 90 - gap] domain."""
import pytest

from src.services import shelf_local as sl
from tests.test_services.test_shelf_local_pool import KEY, _layout, run, trial

RANGES = {"visual": [40, 60], "physical": [40, 60], "spatial": [40, 60]}
GAP = {group: 5.0 for group in RANGES}


@pytest.mark.parametrize("value", [15, 30, 35, 38, 40, 50, 60, 62, 65, 80, 85])
def test_final_id_includes_validation_and_internal_training_gap(value):
    trial = {"split": "test", "part": "id", "scope": {"visual": value, "physical": 50}}
    assert sl.scene_part(trial, RANGES, GAP) == "id"


@pytest.mark.parametrize("value", [10, 14.9, 85.1, 90])
def test_final_excludes_only_margins_beside_heldout(value):
    trial = {"split": "test", "part": "id", "scope": {"visual": value}}
    assert sl.scene_part(trial, RANGES, GAP) is None


@pytest.mark.parametrize("value", [0, 5, 9.9, 90.1, 95, 100])
def test_final_heldout_stays_separate_with_other_factors_in_development_domain(value):
    trial = {"split": "test", "part": "heldout", "scope": {"visual": value, "physical": 80}}
    assert sl.scene_part(trial, RANGES, GAP) == "out"
    trial["scope"]["physical"] = 12
    assert sl.scene_part(trial, RANGES, GAP) is None


def test_final_bounds_follow_each_configured_gap_and_default():
    assert sl.final_id_ranges(RANGES, {"visual": 0, "physical": 8}) == {
        "visual": [10, 90], "physical": [18, 82], "spatial": [15, 85]}
    assert sl.final_id_ranges(RANGES, None) == {group: [15, 85] for group in RANGES}


def test_final_e01_plan_covers_full_domain_without_restricting_to_training_ranges():
    layouts = [_layout(i, "C1", "test", spatial_jitter=30, spatial_behind=75) for i in range(100)]
    layouts += [_layout(100, "C1", "test", spatial_jitter=12, spatial_behind=50)]
    plan = sl.plan_noisy(layouts, set(), RANGES, GAP, {"E01": 100}, {"E01": 5}, "test")
    assert plan["take"] == {"E01": 100} and not plan["short"]
    assert not plan["take_out"] and plan["short_out"] == {"E01": 0}
    assert all(sl.scene_part(t, RANGES, GAP) == "id" for t in plan["trials"])
    values = [t["scope"]["visual"] for t in plan["trials"]]
    assert all(15 <= v <= 85 for v in values)
    assert any(v < 40 for v in values) and any(v > 60 for v in values)
    assert any(35 <= v < 40 or 60 < v <= 65 for v in values)
    assert all(t["scope"]["spatial_jitter"] == 30 and t["scope"]["spatial_behind"] == 75 for t in plan["trials"])
    assert sl.plan_noisy(layouts, set(), RANGES, GAP, {"E01": 1}, None, "dev")["short"] == {"E01": 0}


def test_final_heldout_non_target_factors_use_full_reference_support():
    layout = _layout(1, "C1", "test", spatial_jitter=30, spatial_behind=75)
    trial = sl.noisy_trial(layout, "E07", "heldout", RANGES, GAP)
    assert trial is not None
    assert trial["scope"]["visual"] < 10 or trial["scope"]["visual"] > 90
    assert 15 <= trial["scope"]["physical"] <= 85
    assert sl.scene_part(trial, RANGES, GAP) == "out"


def test_development_still_excludes_gap_around_training_range():
    assert sl.scene_part({"split": "dev", "scope": {"visual": 38}}, RANGES, GAP) is None
    assert sl.scene_part({"split": "test", "part": "id", "scope": {"visual": 38}}, RANGES, GAP) == "id"


def test_final_pool_counts_validation_values_as_id_and_heldout_separately():
    key = {**KEY, "split": "test"}
    record = run("final", {"E01": 2}, "2026-12-06", split="test", kind="final", out_suites={"E07": 1})
    rows = [
        {**trial("reference-a", "E01", True, {"visual": 38}), "split": "test", "part": "id"},
        {**trial("reference-b", "E01", True, {"visual": 80}), "split": "test", "part": "id"},
        {**trial("heldout", "E07", False, {"visual": 5, "physical": 80}), "split": "test", "part": "heldout"},
        {**trial("margin", "E01", False, {"visual": 12}), "split": "test", "part": "id"},
    ]
    result = sl.pool([record], {"final": rows}, key, RANGES, suites=("E01", "E07"), gap=GAP)
    reference = next(s for s in result["suites"] if s["suite"] == "E01")
    assert (reference["k"], reference["n"]) == (2, 2)
    assert [(s["suite"], s["k"], s["n"]) for s in result["out_suites"]] == [("E07", 0, 1)]

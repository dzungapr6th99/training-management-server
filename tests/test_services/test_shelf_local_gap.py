"""Khoảng đệm train–validation và tách seed validation khỏi seed train (spec 009 US1, FR-001–003a)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.models.shelf_local import FilterPreviewRequest, ShelfLocalTrainJobRequest, TrainFilter
from src.services import shelf_local as sl
from tests.test_services.test_flow_jobs import make, model  # noqa: F401  (fixture `make`)
from tests.test_services.test_shelf_local_retrain import R  # noqa: F401
from tests.test_services.test_shelf_local_validation import svc, write_dataset  # noqa: F401  (fixture `svc`)

FIX = Path(__file__).resolve().parents[1] / "fixtures" / "shelf_local_009" / "scenes_v2_dev.jsonl"
G5 = {"visual": 5.0, "spatial": 5.0, "physical": 5.0}
R2575 = {"visual": [25.0, 75.0], "spatial": [25.0, 75.0], "physical": [25.0, 75.0]}


def test_scene_class_rules():
    r = {"visual": [25.0, 75.0]}
    assert sl.scene_class({"visual": 25.0}, r, G5) == "in" and sl.scene_class({"visual": 75.0}, r, G5) == "in"
    assert sl.scene_class({"visual": 20.0}, r, G5) == "gap" and sl.scene_class({"visual": 80.0}, r, G5) == "gap"
    assert sl.scene_class({"visual": 19.9}, r, G5) == "ood" and sl.scene_class({"visual": 80.1}, r, G5) == "ood"
    assert sl.scene_class({}, r, G5) == "in" and sl.scene_class({"visual": 50.0}, r, G5) == "in"
    # lớp xa nhất thắng: một nhóm trong đệm, một nhóm ngoài
    both = {"visual": [25.0, 75.0], "physical": [25.0, 75.0]}
    assert sl.scene_class({"visual": 22.0, "physical": 82.0}, both, G5) == "ood"
    assert sl.scene_class({"visual": 22.0, "physical": 60.0}, both, G5) == "gap"
    assert sl.scene_class({"spatial_jitter": 78.0}, {"spatial": [25.0, 75.0]}, G5) == "gap"  # khóa sim → nhóm


def test_label_scenario_with_gap_and_without():
    r = {"visual": [25.0, 75.0]}
    assert sl.label_scenario({"visual": 22.0}, r, "dev", G5) == "gap"
    assert sl.label_scenario({"visual": 22.0}, r, "dev") == "ood"  # checkpoint cũ: không có đệm
    assert sl.label_scenario({"visual": 22.0}, r, "test", G5) == "test"


def test_validation_classes_match_offline_count():
    scenes = [json.loads(line) for line in FIX.read_text(encoding="utf-8").splitlines()]
    by: dict[str, list] = {}
    for x in scenes:
        by.setdefault(x["suite"], []).append(x)
    out = sl.validation_classes(by, R2575, G5)
    for suite, xs in by.items():
        want = {"in": 0, "gap": 0, "ood": 0}
        for x in xs:
            if x["feasible"]:
                want[sl.scene_class(x["scope"], R2575, G5)] += 1
        assert out["by_suite"][suite] == want
    assert sum(sum(c.values()) for c in out["by_suite"].values()) == sum(1 for x in scenes if x["feasible"])
    assert set(out["ood_short"]) == set(by)  # fixture nhỏ: mọi suite dưới 20 kịch bản OOD


def test_check_filter_ranges_errors_vs_warnings():
    assert sl.check_filter_ranges(R2575, G5) == ([], [])
    errs, warns = sl.check_filter_ranges({"visual": [15.0, 85.0]}, {"visual": 5.0})
    assert errs == [] and len(warns) == 1
    assert "không còn vùng kiểm tổng quát" in warns[0] and "thu hẹp còn 30–70" in warns[0]
    errs, warns = sl.check_filter_ranges({"visual": [25.0, 70.0]}, {"visual": 7.0})  # dưới 25−7−17=1, trên 83−70−7=6
    assert errs == [] and "chỉ còn 7" in warns[0]
    errs, _ = sl.check_filter_ranges({"visual": [5.0, 50.0], "spatial": [40.0, 45.0]}, G5)
    assert any("Final Test" in e for e in errs) and any("rộng ít nhất" in e for e in errs)
    errs, _ = sl.check_filter_ranges({"visual": [30.0, 70.0]}, {"visual": 45.0})
    assert any("0–40" in e for e in errs)
    assert sl.ood_space({"visual": [25.0, 75.0]}, {"visual": 5.0}) == {"visual": {"below": 5.0, "above": 5.0}}


def test_gap_value_bounds_in_request_model():
    with pytest.raises(ValueError):
        TrainFilter(ranges=R2575, gap={"visual": 41})
    with pytest.raises(ValueError):
        FilterPreviewRequest(dataset_id="x", ranges=R2575, gap={"visual": -1})
    assert TrainFilter(ranges=R2575, gap={"visual": 0}).gap == {"visual": 0}


def test_plan_trials_never_schedules_gap_scenes_and_drops_seed_overlap():
    by = {"E07": [{"id": f"E07-dev-{i}", "suite": "E07", "feasible": True, "seed": s, "scope": {"visual": v}}
                  for i, (v, s) in enumerate([(22.0, 1_030_000), (50.0, 5_100), (60.0, 1_030_002), (90.0, 1_030_003)])]}
    p = sl.plan_trials(by, set(), {"visual": [25.0, 75.0]}, {"E07": 4}, G5, exclude_seeds=set(range(5_000, 5_305)))
    assert p["take"] == {"E07": 1} and p["seed_overlap"] == 1
    assert set(p["skip"]) == {"E07-dev-0", "E07-dev-1", "E07-dev-3"}  # đệm, trùng seed, ngoài khoảng
    p = sl.plan_trials(by, set(), {"visual": [25.0, 75.0]}, {"E07": 4}, G5, exclude_seeds=None)
    assert p["seed_overlap"] == 0 and "E07-dev-1" not in p["skip"]


def test_in_vs_ood_excludes_gap_and_seed_overlap():
    trials = [{"scenario": f"s{i}", "split": "dev", "seed": seed, "scope": {"visual": v}, "success": ok}
              for i, (v, ok, seed) in enumerate([(50.0, True, 1_030_000), (60.0, False, 1_030_001),
                                                 (22.0, True, 1_030_002), (82.0, False, 1_030_003),
                                                 (55.0, True, 5_100)])]
    out = sl.in_vs_ood(trials, {"visual": [25.0, 75.0]}, G5, exclude_seeds={5_100})
    assert (out["in"]["k"], out["in"]["n"]) == (1, 2) and (out["ood"]["k"], out["ood"]["n"]) == (0, 1)
    assert out["gap_runs_excluded"] == 1 and out["seed_overlap"] == 1
    assert sl.in_vs_ood(trials, None, G5) is None


# ------------------------------------------------------------------ backend (T024, T067)
def test_training_seeds_from_selection_or_none(svc):  # noqa: F811
    s, _, _, root = svc
    write_dataset(root, "shelf_local_full", [f"episode_{i:06d}.npz" for i in range(5_000, 5_305)])
    seeds = s.training_seeds("shelf_local_full")
    assert 5_100 in seeds and 1_030_000 not in seeds and len(seeds) == 305
    meta = root / "datasets" / "lerobot" / "shelf_local_old" / "meta"
    meta.mkdir(parents=True)
    (meta / "studio.json").write_text(json.dumps({"seed_first": 0, "seed_last": 39999}))
    assert s.training_seeds("shelf_local_old") is None  # không có danh sách chính xác: không loại gì
    (meta / "episode_scope.jsonl").write_text(json.dumps({"episode_index": 0, "seed": 7}) + "\n"
                                              + json.dumps({"episode_index": 1, "file": "episode_000009.npz"}) + "\n")
    assert s.training_seeds("shelf_local_old") == {7, 9}


def test_preview_reports_gap_classes_warnings_and_ok(svc):  # noqa: F811
    s, _, _, root = svc
    write_dataset(root, "shelf_local_all", [f"episode_{i:06d}.npz" for i in range(40)])
    p = s.filter_preview(FilterPreviewRequest(dataset_id="shelf_local_all", ranges=R))
    assert p.gap == {"visual": 5.0, "spatial": 5.0, "physical": 5.0}  # mặc định 5 mỗi nhóm có lọc
    e07 = p.val_classes["E07"]
    assert e07.in_ + e07.gap + e07.ood == 27 and e07.in_ == p.val_by_suite["E07"]
    wide = {g: [15.0, 85.0] for g in ("visual", "spatial", "physical")}
    p = s.filter_preview(FilterPreviewRequest(dataset_id="shelf_local_all", ranges=wide))
    assert p.ok and p.range_errors == [] and len([w for w in p.range_warnings if "khoảng đệm" in w]) == 3
    assert p.ood_space["visual"] == {"below": 0.0, "above": 0.0}


def test_train_job_stores_gap_and_warnings(svc):  # noqa: F811
    s, jobs, _, root = svc
    write_dataset(root, "shelf_local_all", [f"episode_{i:06d}.npz" for i in range(40)])
    s.submit_train_job(ShelfLocalTrainJobRequest(dataset_id="shelf_local_all", steps=100, run_name="g1",
                                                 filter=TrainFilter(ranges={"visual": [15.0, 85.0]}, gap={"visual": 5})))
    flt = jobs.trains[-1]["params"]["filter"]
    assert flt["gap"] == {"visual": 5.0} and flt["warnings"] and flt["ood_space"]["visual"]["below"] == 0.0
    s.submit_train_job(ShelfLocalTrainJobRequest(dataset_id="shelf_local_all", steps=100, run_name="g2",
                                                 filter=TrainFilter(ranges={"visual": [25.0, 75.0]})))
    assert jobs.trains[-1]["params"]["filter"]["gap"] == {"visual": 5.0}


def test_train_gap_defaults_to_none_for_old_checkpoints(svc, monkeypatch):  # noqa: F811
    s = svc[0]
    monkeypatch.setattr(s, "_train_job_params", lambda m: {"filter": {"ranges": R}})
    assert s._train_gap("old/000100") is None
    monkeypatch.setattr(s, "_train_job_params", lambda m: {"filter": {"ranges": R, "gap": {"visual": 5}}})
    assert s._train_gap("new/000100") == {"visual": 5.0}


def test_validation_keeps_gap_from_final_test_zone():
    """Đệm sát vùng Final Test (10–15, 85–90 với đệm 5): không bao giờ là validation, kể cả khi nhóm khác OOD hay khi
    khoảng train của checkpoint cũ phủ tới đó."""
    r = {"visual": [40.0, 60.0], "physical": [40.0, 60.0]}
    assert sl.scene_class({"visual": 12.0}, r, G5) == "gap" and sl.scene_class({"visual": 88.0}, r, G5) == "gap"
    assert sl.scene_class({"visual": 15.0}, r, G5) == "ood" and sl.scene_class({"visual": 85.0}, r, G5) == "ood"
    assert sl.scene_class({"visual": 12.0, "physical": 25.0}, r, G5) == "gap"  # đệm test thắng OOD
    assert sl.scene_class({"visual": 12.0}, {"visual": [10.0, 60.0]}, G5) == "gap"  # checkpoint cũ train từ 10
    assert sl.scene_class({"visual": 12.0}, r, None) == "ood"  # không có đệm: như cũ


def test_train_range_must_keep_gap_from_final_test():
    errors, _ = sl.check_filter_ranges({"visual": [12.0, 60.0]}, {"visual": 5.0})
    assert any("cách vùng Final Test ít nhất 5" in e for e in errors)
    errors, _ = sl.check_filter_ranges({"visual": [40.0, 88.0]}, {"visual": 5.0})
    assert any("tới 85" in e for e in errors)
    assert sl.check_filter_ranges({"visual": [15.0, 85.0]}, {"visual": 5.0})[0] == []
    # vùng 10–15 vừa là đệm train–validation vừa là đệm sát test: train 15–60 không còn OOD phía dưới
    assert sl.ood_space({"visual": [15.0, 60.0]}, {"visual": 5.0})["visual"] == {"below": 0.0, "above": 20.0}
    assert sl.ood_space({"visual": [30.0, 70.0]}, {"visual": 5.0})["visual"] == {"below": 10.0, "above": 10.0}
    # gợi ý thu hẹp chừa mỗi phía đệm + OOD 10 + đệm sát test
    _, warns = sl.check_filter_ranges({"visual": [20.0, 80.0]}, {"visual": 5.0})
    assert any("thu hẹp còn 30–70" in w for w in warns)

"""Lọc DR ở bước Huấn luyện, chỉ số nghiệp vụ, so sánh / cải thiện của tác vụ shelfpicking_local_data (spec 008)."""

from __future__ import annotations

import pytest

from src.models.shelf_local import ImproveRangesRequest, ShelfLocalTrainJobRequest, TrainFilter
from src.models.training import StudioInvalidError
from src.services import shelf_local as sl
from tests.test_services.test_flow_jobs import make  # noqa: F401  (fixture `make`)
from tests.test_services.test_shelf_local_retrain import R
from tests.test_services.test_shelf_local_validation import svc, write_dataset  # noqa: F401  (fixture `svc`)


def test_filter_episodes_keeps_index_order_and_samples_with_seed():
    scopes = [{"visual": v} for v in (10, 30, 50, 70, 90)] + [None]
    f = sl.filter_episodes(scopes, {"visual": [25, 75]})
    assert f == {"total": 6, "known": 5, "available": 3, "episodes": [1, 2, 3]}
    a = sl.filter_episodes(scopes, {"visual": [25, 75]}, demos=2, seed=1)["episodes"]
    assert a == sl.filter_episodes(scopes, {"visual": [25, 75]}, demos=2, seed=1)["episodes"] and len(a) == 2
    with pytest.raises(ValueError, match="3 episode"):
        sl.filter_episodes(scopes, {"visual": [25, 75]}, demos=4)


def test_episode_scopes_follow_selection_order():
    pool = [{"file": "b.npz", "scope": {"visual": 1}}, {"file": "a.npz", "scope": {"visual": 2}}]
    assert sl.episode_scopes(["a.npz", "x.npz", "b.npz"], pool) == [{"visual": 2}, None, {"visual": 1}]


def test_business_metrics_nominal_perturbed_cost():
    suites = [{"suite": "E01", "k": 4, "n": 5}, {"suite": "E07", "k": 1, "n": 5}, {"suite": "C1", "k": 0, "n": 0}]
    trials = [{"infer_ms_mean": 100, "infer_ms_p95": 150, "vram_peak_gib": 0.9, "wall_s": 30}] * 10
    m = sl.business_metrics(suites, trials, gpu_cost_per_hour=3.6)
    assert m["nominal_rate"] == 0.8 and m["perturbed_rate"] == 0.2 and m["robustness_delta"] == 0.6
    assert m["overall_k"] == 5 and m["overall_n"] == 10 and 0 <= m["overall_lo"] < 0.5 < m["overall_hi"]
    assert m["infer_ms_p95"] == 150 and m["infer_ms_p95_from"] == "trial_p95" and m["vram_peak_gib"] == 0.9
    assert m["gpu_s_per_success"] == 60.0 and m["cost_per_success_usd"] == 0.06
    z = sl.business_metrics([{"suite": "E01", "k": 0, "n": 5}], [{"infer_ms_mean": 100, "wall_s": 30}])
    assert z["gpu_s_per_success"] is None and z["infer_ms_p95_from"] == "trial_mean" and z["overall_lo"] == 0.0


def test_improve_ranges_pads_and_clamps_to_dev_band():
    scenes = [{"scope": {"visual": 50.0, "spatial_jitter": 15.0, "physical": 50.0}},
              {"scope": {"visual": 72.0, "spatial_behind": 35.0}}]
    r = sl.improve_ranges(scenes)
    assert r == {"visual": [62.0, 82.0], "spatial": [15.0, 45.0], "physical": [40.0, 60.0]}  # không có nhóm kích thước
    wide = sl.improve_ranges([{"scope": {"visual": 12.0}}, {"scope": {"visual": 88.0}}])
    assert wide["visual"] == [15.0, 85.0]  # không vi phạm luật khoảng của check_ranges
    edge = sl.improve_ranges([{"scope": {"visual": 12.0, "spatial_jitter": 89.0, "geometry": 70.0}}])
    assert edge["visual"] == [15.0, 25.0] and edge["spatial"] == [75.0, 85.0]  # rộng ít nhất 10
    assert "geometry" not in edge and sl.check_filter_ranges(edge)[0] == []


def test_train_job_with_filter_passes_episodes_and_records_ranges(svc):  # noqa: F811
    s, jobs, _, root = svc
    write_dataset(root, "shelf_local_all", [f"episode_{i:06d}.npz" for i in range(40)])
    req = ShelfLocalTrainJobRequest(dataset_id="shelf_local_all", model_type="smolvla", steps=100, run_name="f1",
                                    filter=TrainFilter(ranges=R, demos=10, seed=3))
    s.submit_train_job(req)
    t = jobs.trains[-1]
    assert len(t["episodes"]) == 10 and all(8 <= i <= 32 for i in t["episodes"]) and t["episodes"] == sorted(t["episodes"])
    assert t["params"]["filter"]["ranges"] == {g: v for g, v in R.items() if g != "geometry"}
    assert t["params"]["filter"]["available"] == 25
    s.submit_train_job(req.model_copy(update={"filter": None}))
    assert "episodes" not in jobs.trains[-1]
    with pytest.raises(StudioInvalidError, match="DR"):
        s.submit_train_job(req.model_copy(update={"dataset_id": "shelf_local_khong_dr"}))
    with pytest.raises(StudioInvalidError, match="25"):
        s.submit_train_job(req.model_copy(update={"filter": TrainFilter(ranges=R, demos=30)}))


def test_train_job_forwards_policy_preset_and_params(svc):  # noqa: F811
    """Form Copilot gửi preset / khối fine-tune / tham số của policy qua route shelf-local như route train chung."""
    s, jobs, _, root = svc
    write_dataset(root, "shelf_local_all", [f"episode_{i:06d}.npz" for i in range(40)])
    req = ShelfLocalTrainJobRequest(dataset_id="shelf_local_all", model_type="act", steps=100, run_name="p1",
                                    mode_id="short_chunk_50", modules={"vision": False}, params={"kl_weight": 5.0})
    s.submit_train_job(req)
    assert jobs.trains[-1]["policy"] == {"mode_id": "short_chunk_50", "modules": {"vision": False},
                                         "params": {"kl_weight": 5.0}}
    s.submit_train_job(req.model_copy(update={"mode_id": None, "modules": None, "params": None}))
    assert "policy" not in jobs.trains[-1]  # không chọn gì: đường train như trước


def test_train_ranges_prefer_filter_of_train_job(svc, monkeypatch):  # noqa: F811
    s, _, flow, _ = svc
    monkeypatch.setattr(flow, "_train_ranges", lambda m: {"visual": [10, 90]})
    monkeypatch.setattr(s, "_train_job_params", lambda m: {"filter": {"ranges": {"visual": [30, 60]}}})
    assert s._train_ranges("f1/000100") == {"visual": [30, 60]}
    monkeypatch.setattr(s, "_train_job_params", lambda m: {})
    assert s._train_ranges("f1/000100") == {"visual": [10, 90]}


def test_improve_ranges_reads_selected_dev_scenes(svc):  # noqa: F811
    s, *_ = svc
    out = s.improve_ranges(ImproveRangesRequest(version="v2", model_id="act_local/030000",
                                                scenario_ids=["E07-dev-2", "E07-dev-5"]))
    assert out.selected == 2 and out.ranges["visual"] == [15.0, 35.0]  # E07-dev-2 = 16, -5 = 25 → [6, 35] kẹp 15


def test_filter_ranges_drop_geometry_and_check_only_filter_groups():
    raw = {"visual": [30, 70], "geometry": [10, 90], "physical": ["40", 60]}
    r = sl.filter_ranges(raw)
    assert r == {"visual": [30.0, 70.0], "physical": [40.0, 60.0]}  # kích thước không lọc được
    assert sl.check_filter_ranges(r) == ([], [])  # không đòi đủ bốn nhóm như bước sinh dữ liệu
    errs, warns = sl.check_filter_ranges({"visual": [5.0, 50.0], "spatial": [40.0, 45.0], "physical": [10.0, 90.0]})
    assert any("Final Test" in e for e in errs) and any("rộng ít nhất" in e for e in errs)
    # spec 009 FR-003: thiếu vùng OOD chỉ là cảnh báo, không chặn
    assert not any("kiểm tổng quát" in e for e in errs) and any("Cân nặng" in w or "kiểm tổng quát" in w for w in warns)


def test_progress_funnel_counts_steps_with_measured_n_and_medians():
    trials = [
        {"closed_in_shelf": True, "held_target_in_shelf": True, "extracted_target": True, "target_in_tote": True,
         "time_to_place_s": 9.0, "max_neighbor_shift_cm": 0.4},
        {"closed_in_shelf": True, "held_target_in_shelf": True, "extracted_target": False, "target_in_tote": False,
         "max_neighbor_shift_cm": 2.0},
        {"closed_in_shelf": True, "held_target_in_shelf": False, "extracted_target": False, "target_in_tote": False,
         "max_neighbor_shift_cm": 1.0},
        {"success": False},  # bản ghi cũ không có cờ: không tính là "không đạt"
    ]
    p = sl.progress(trials)
    by = {s["key"]: (s["k"], s["n"]) for s in p["steps"]}
    assert p["n"] == 4 and [s["key"] for s in p["steps"]] == [k for k, _ in sl.PROGRESS_STEPS]
    assert by == {"closed_in_shelf": (3, 3), "held_target_in_shelf": (2, 3), "extracted_target": (1, 3),
                  "target_in_tote": (1, 3)}
    assert p["time_to_place_median_s"] == 9.0 and p["neighbor_shift_median_cm"] == 1.0
    assert sl.progress([])["steps"][0] == {"key": "closed_in_shelf", "label": "Đóng kẹp trong ô", "k": 0, "n": 0}


def test_pooled_result_carries_progress_per_suite_and_overall():
    run = {"run_id": "r1", "kind": "screening", "task": sl.TASK, "label": "m", "version": "v2", "split": "dev",
           "sim_version": "s", "threshold": 0.8, "suites": {"E01": 2}, "status": "done"}
    key = {k: run[k] for k in ("task", "label", "version", "split", "sim_version", "threshold")}
    trials = {"r1": [{"scenario": "E01-dev-0", "suite": "E01", "success": False, "closed_in_shelf": True,
                      "held_target_in_shelf": True, "fc": {}},
                     {"scenario": "E01-dev-1", "suite": "E01", "success": False, "closed_in_shelf": True,
                      "held_target_in_shelf": False, "fc": {}}]}
    out = sl.pool([run], trials, key)
    e01 = next(s for s in out["suites"] if s["suite"] == "E01")
    held = next(s for s in e01["progress"]["steps"] if s["key"] == "held_target_in_shelf")
    assert (held["k"], held["n"]) == (1, 2) and out["progress"]["n"] == 2

"""Kết luận suite và tóm tắt lượt đánh giá shelf picking (đề xuất của Đạt: năm trạng thái, Wilson 95%)."""

from src.services.shelf_eval import outcome, scenario_label, suite_state, summarize


def test_five_states():
    assert suite_state(20, 20, 20, 0.8)["state"] == "pass"  # cận dưới 0,84 ≥ 0,8
    assert suite_state(19, 20, 20, 0.8)["state"] == "inconclusive"  # 20 trial: gần như chỉ 20/20 mới Đạt
    assert suite_state(10, 20, 20, 0.8)["state"] == "fail"  # cận trên 0,70 < 0,8
    assert suite_state(10, 10, 20, 0.8)["state"] == "incomplete"  # thiếu trial không thành Đạt
    assert suite_state(0, 0, 0, 0.8, supported=False)["state"] == "unsupported"


def test_id_ood_label_from_the_model_train_range():
    ranges = {"visual": [25, 75], "spatial": [25, 75], "physical": [25, 75], "geometry": [25, 75]}
    sc = {"split": "dev", "scope": {"visual": 50.0, "physical": 80.0, "spatial_jitter": 50.0}}
    assert scenario_label(sc, ranges) == "ood"
    assert scenario_label({**sc, "scope": {"physical": 70.0}}, ranges) == "id"
    assert scenario_label({**sc, "scope": {"spatial_behind": 20.0}}, ranges) == "ood"  # vị trí / độ chật: nhóm spatial
    assert scenario_label({"split": "test", "scope": {}}, ranges) == "test"
    assert scenario_label(sc, None) == "unknown"


def manifest(n_e01=2, n_e07=2):
    scs = [{"id": f"E01-dev-{i}", "suite": "E01", "split": "dev", "feasible": True, "scope": {}} for i in range(n_e01)]
    scs += [{"id": f"E07-dev-{i}", "suite": "E07", "split": "dev", "feasible": True, "scope": {"visual": 80.0}}
            for i in range(n_e07)]
    scs.append({"id": "E07-dev-x", "suite": "E07", "split": "dev", "feasible": False, "scope": {"visual": 20.0}})
    return {"split": "dev", "unsupported": ["E03", "E05", "E06", "C3"], "scenarios": scs}


def test_summary_counts_only_feasible_scenes_and_keeps_the_last_record():
    recs = [{"scenario": "E01-dev-0", "first_attempt_success": False},
            {"scenario": "E01-dev-0", "first_attempt_success": True, "time_to_place_s": 14.0},  # chạy lại
            {"scenario": "E01-dev-1", "first_attempt_success": True, "time_to_place_s": 16.0},
            {"scenario": "E07-dev-0", "first_attempt_success": False, "handoff": True, "dragged": ["red box"]}]
    s = summarize(manifest(), recs, 0.8, ranges={"visual": [25, 75]})
    by = {x["suite"]: x for x in s["suites"]}
    assert by["E01"]["k"] == 2 and by["E01"]["n"] == 2 and by["E01"]["time_to_place_median_s"] == 15.0
    assert by["E07"]["planned"] == 2 and by["E07"]["n"] == 1 and by["E07"]["state"] == "incomplete"
    assert by["E07"]["handoffs"] == 1 and by["E07"]["dragged"] == 1 and by["E07"]["by_label"] == {"ood": {"k": 0, "n": 1}}
    assert by["E03"]["state"] == "unsupported" and by["E08"]["state"] == "unsupported"  # không có trong manifest
    assert s["outcome"] == "inconclusive"


def test_failure_classes_are_counted_per_suite_and_old_records_give_none():
    recs = [{"scenario": "E01-dev-0", "first_attempt_success": False, "missed_grasp": True, "extraction_failure": False,
             "tilted": [], "placement_failure": False},
            {"scenario": "E01-dev-1", "first_attempt_success": False, "missed_grasp": True, "extraction_failure": True,
             "tilted": ["red box"], "placement_failure": False},  # không loại trừ nhau: một episode tính ở nhiều lớp
            {"scenario": "E07-dev-0", "first_attempt_success": False, "handoff": True},  # bản ghi cũ, chưa có trường
            {"scenario": "E07-dev-1", "first_attempt_success": True}]
    by = {x["suite"]: x for x in summarize(manifest(), recs, 0.8)["suites"]}
    assert (by["E01"]["missed_grasp"], by["E01"]["extraction_failure"], by["E01"]["tilted"],
            by["E01"]["placement_failure"]) == (2, 1, 1, 0)
    assert by["E07"]["missed_grasp"] is None and by["E07"]["placement_failure"] is None  # không đọc thành "0 lỗi"
    assert by["E03"].get("missed_grasp") is None  # suite chưa hỗ trợ


def test_outcome():
    assert outcome([{"state": "pass"}, {"state": "unsupported"}]) == "pass_partial"
    assert outcome([{"state": "pass"}, {"state": "fail"}, {"state": "inconclusive"}]) == "fail"
    assert outcome([{"state": "pass"}]) == "pass"

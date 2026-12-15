"""Gộp lượt, gợi ý, nhãn ID / OOD, seed bộ kịch bản của tác vụ shelfpicking_local_data (spec 008)."""

from __future__ import annotations

import pytest

from src.services import shelf_local as sl
from src.services.studio_indexer import wilson

KEY = {"task": sl.TASK, "label": "act_v1", "version": "v1", "split": "dev", "sim_version": "s1", "threshold": 0.8}


def trial(sc: str, suite: str, ok: bool, scope=None, fc=None, stage="placed"):
    return {"scenario": sc, "suite": suite, "split": "dev", "success": ok, "stage": stage, "scope": scope or {},
            "fc": fc or {k: False for k in sl.FC_KEYS}}


def run(rid: str, suites: dict, started: str, **kw):
    return {"run_id": rid, "kind": kw.pop("kind", "screening"), "suites": suites, "started": started, "status": "done",
            **KEY, **kw}


def test_seed_base_and_slots_do_not_overlap_between_versions():
    assert sl.seed_base("dev", "v1") == 1_000_000 and sl.seed_base("test", "v2") == 2_030_000
    last_v1 = sl.slot_seed(sl.seed_base("dev", "v1"), "C3", sl.SLOT_CAP - 1)
    assert last_v1 < sl.seed_base("dev", "v2")
    with pytest.raises(ValueError):
        sl.slot_seed(1_000_000, "E01", sl.SLOT_CAP)


def test_classify_and_suggested_extra():
    assert sl.classify_suite(20, 20, 20, 0.8) == "strong"
    assert sl.classify_suite(9, 20, 20, 0.8) == "weak"
    assert sl.classify_suite(16, 20, 20, 0.8) == "needs_more"
    assert sl.classify_suite(10, 12, 20, 0.8) == "incomplete"
    assert sl.suggested_extra(13, 20, 0.8, slots_left=500) == 10
    assert sl.suggested_extra(16, 20, 0.8, slots_left=500) is None  # đúng bằng ngưỡng: không tách được trong trần
    assert sl.suggested_extra(13, 20, 0.8, slots_left=5) is None  # hết kịch bản


def test_summarize_run_counts_measured_classes_and_refusals():
    rows = [trial("a", "E01", True), trial("b", "E01", False, fc={**{k: False for k in sl.FC_KEYS}, "FC02": True}),
            {"scenario": "c", "suite": "E01", "success": False, "stage": "placed", "fc": {k: None for k in sl.FC_KEYS}},
            trial("d", "E01", False, stage="refused")]
    s = sl.summarize_run(rows)
    assert (s["k"], s["n"], s["refused"]) == (1, 3, 1)
    assert s["fc"]["FC02"] == {"count": 1, "measured_n": 2}
    assert (s["lo"], s["hi"]) == wilson(1, 3)


def test_pool_sums_counts_not_rates_and_keeps_other_suites():
    r1 = run("r1", {"E02": 20, "E01": 20}, "2026-12-01T10:00")
    r2 = run("r2", {"E02": 20}, "2026-12-01T11:00", kind="extend")
    t1 = [trial(f"E02-dev-{i}", "E02", i < 16) for i in range(20)] + [trial(f"E01-dev-{i}", "E01", True) for i in range(20)]
    t2 = [trial(f"E02-dev-{20 + i}", "E02", i < 19) for i in range(20)]
    out = sl.pool([r1, r2], {"r1": t1, "r2": t2}, KEY)
    e02 = next(s for s in out["suites"] if s["suite"] == "E02")
    assert (e02["k"], e02["n"], e02["rounds"]) == (35, 40, 2)
    assert (e02["lo"], e02["hi"]) == wilson(35, 40)
    assert e02["cap_left"] == 60 and [r["n"] for r in e02["runs"]] == [20, 20]
    e01 = next(s for s in out["suites"] if s["suite"] == "E01")
    assert (e01["k"], e01["n"], e01["state"], e01["rounds"]) == (20, 20, "strong", 1)


def test_pool_last_record_per_scenario_and_excluded_runs():
    r1 = run("r1", {"E01": 2}, "2026-12-01T10:00")
    r2 = run("r2", {"E01": 2}, "2026-12-01T11:00", sim_version="s0")
    r3 = run("r3", {"E01": 1}, "2026-12-01T12:00", kind="extend")  # chạy lại kịch bản E01-dev-1
    t = {"r1": [trial("E01-dev-0", "E01", True), trial("E01-dev-1", "E01", False)],
         "r2": [trial("x", "E01", True)], "r3": [trial("E01-dev-1", "E01", True)]}
    out = sl.pool([r1, r2, r3], t, KEY)
    e01 = next(s for s in out["suites"] if s["suite"] == "E01")
    assert (e01["k"], e01["n"]) == (2, 2)  # không đếm hai lần
    assert out["excluded_runs"] == [{"run_id": "r2", "mismatch": {"sim_version": ["s0", "s1"]}}]


def test_failed_run_without_trials_does_not_block_classification():
    bad = run("r0", {"E01": 20}, "2026-12-01T09:00", status="failed")  # vd: policy server không khởi động
    ok = run("r1", {"E01": 20}, "2026-12-01T10:00")
    out = sl.pool([bad, ok], {"r0": [], "r1": [trial(f"E01-dev-{i}", "E01", False) for i in range(20)]}, KEY)
    e01 = next(s for s in out["suites"] if s["suite"] == "E01")
    assert (e01["k"], e01["n"], e01["state"], e01["rounds"]) == (0, 20, "weak", 1)


def test_older_run_without_trials_left_running_does_not_block_classification():
    # như run-001/020000: hai lượt đủ suite dừng sau khi nạp model (vẫn ghi `running`, 0 trial), lượt E01 sau có 2/10
    stuck = [run(f"r{i}", {"E01": 20, "E02": 20}, f"2026-12-04T12:4{i}", status="running") for i in range(2)]
    ok = run("r9", {"E01": 10}, "2026-12-04T12:54", status="running")
    rows = [trial(f"E01-dev-{i}", "E01", i < 2) for i in range(10)]
    out = sl.pool([*stuck, ok], {"r0": [], "r1": [], "r9": rows}, KEY)
    e01 = next(s for s in out["suites"] if s["suite"] == "E01")
    assert (e01["k"], e01["n"], e01["state"], e01["rounds"]) == (2, 10, "weak", 1)
    assert next(s for s in out["suites"] if s["suite"] == "E02")["state"] == "unsupported"


def test_newest_run_without_trials_yet_keeps_suite_incomplete():
    done = run("r1", {"E01": 10}, "2026-12-04T10:00")
    live = run("r2", {"E01": 10}, "2026-12-04T11:00", status="running", kind="extend")  # vừa gửi, chưa có trial
    out = sl.pool([done, live], {"r1": [trial(f"E01-dev-{i}", "E01", False) for i in range(10)], "r2": []}, KEY)
    e01 = next(s for s in out["suites"] if s["suite"] == "E01")
    assert (e01["n"], e01["state"], e01["rounds"]) == (10, "incomplete", 2)


def test_older_queued_extension_still_counts_as_planned():
    # Hai lượt extend xếp hàng liền nhau, lượt sau xong trước: lượt trước (job còn chờ) vẫn là trial dự kiến.
    done = run("r1", {"E01": 10}, "2026-12-04T10:00")
    queued = run("r2", {"E01": 10}, "2026-12-04T11:00", status="running", job_status="queued", kind="extend")
    newest = run("r3", {"E01": 10}, "2026-12-04T11:05", kind="extend")
    rows = {"r1": [trial(f"E01-dev-{i}", "E01", True) for i in range(10)], "r2": [],
            "r3": [trial(f"E01-dev-{10 + i}", "E01", True) for i in range(10)]}
    e01 = next(s for s in sl.pool([done, queued, newest], rows, KEY)["suites"] if s["suite"] == "E01")
    assert (e01["n"], e01["state"], e01["rounds"]) == (20, "incomplete", 3)
    # Job đã ngắt (interrupted, file vẫn ghi `running`) và không có trial: không giữ suite ở "incomplete".
    stuck = {**queued, "job_status": "interrupted"}
    e01 = next(s for s in sl.pool([done, stuck, newest], rows, KEY)["suites"] if s["suite"] == "E01")
    assert (e01["n"], e01["state"], e01["rounds"]) == (20, "strong", 2)


def test_id_ood_labels_and_weak_side():
    ranges = {"visual": [25, 75], "spatial": [25, 75], "geometry": [25, 75], "physical": [25, 75]}
    assert sl.label_scenario({"visual": 60}, ranges) == "id"
    assert sl.label_scenario({"visual": 85}, ranges) == "ood"
    assert sl.label_scenario({"geometry": 15}, ranges) == "ood"
    assert sl.label_scenario({"visual": 85}, None) == "unknown"
    assert sl.label_scenario({"visual": 5}, ranges, "test") == "test"
    # spec 009: trạng thái suite chỉ tính trial trong khoảng; trial OOD vào bảng riêng `out_suites` (chỉ cảnh báo)
    rows = ([trial(f"E07-dev-{i}", "E07", True, {"visual": 50}) for i in range(20)]
            + [trial(f"E07-dev-{20 + i}", "E07", i < 4, {"visual": 85}) for i in range(10)])
    out = sl.pool([run("r1", {"E07": 20}, "t", out_suites={"E07": 10})], {"r1": rows}, KEY, train_ranges=ranges)
    e07 = next(s for s in out["suites"] if s["suite"] == "E07")
    assert (e07["k"], e07["n"], e07["state"]) == (20, 20, "strong") and "ood" not in e07["by_label"]
    ood = next(s for s in out["out_suites"] if s["suite"] == "E07")
    assert (ood["k"], ood["n"], ood["state"]) == (4, 10, "weak") and ood["weak_side"] == {"visual": "high"}
    assert [s["suite"] for s in out["out_suites"]] == ["E07"] and out["weakest"] is None
    assert out["out_outcome"] == {"state": "weak", "weak": ["E07"], "open": [], "k": 4, "n": 10}



def test_run_recorded_before_spec_009_keeps_every_trial_in_the_suite_table():
    # Lượt không có khóa `out_suites` (ghi trước spec 009, vd. số minh hoạ): `suites` là số dự kiến của MỌI trial, nên
    # trial ngoài khoảng vẫn tính vào bảng suite như cũ thay vì rơi khỏi cả hai bảng và treo suite ở "incomplete".
    ranges = {"visual": [25, 75], "spatial": [25, 75], "geometry": [25, 75], "physical": [25, 75]}
    rows = ([trial(f"E07-dev-{i}", "E07", True, {"visual": 50}) for i in range(10)]
            + [trial(f"E07-dev-{10 + i}", "E07", i < 4, {"visual": 85}) for i in range(10)])
    out = sl.pool([run("r1", {"E07": 20}, "t")], {"r1": rows}, KEY, train_ranges=ranges)
    e07 = next(s for s in out["suites"] if s["suite"] == "E07")
    assert (e07["k"], e07["n"], e07["state"]) == (14, 20, "weak") and out["out_suites"] == []  # 70%: Không đạt (12/12)
    assert (out["metrics"]["overall_k"], out["metrics"]["overall_n"]) == (14, 20)
    # cùng dữ liệu ghi theo spec 009 vẫn tách bảng như trước
    split = sl.pool([run("r1", {"E07": 10}, "t", out_suites={"E07": 10})], {"r1": rows}, KEY, train_ranges=ranges)
    assert [(s["k"], s["n"]) for s in split["suites"] if s["suite"] == "E07"] == [(10, 10)]
    assert [(s["k"], s["n"]) for s in split["out_suites"]] == [(4, 10)]

def test_scene_part_for_dev_and_test_trials():
    ranges = {"visual": [30, 70], "spatial": [30, 70], "physical": [30, 70]}
    test = lambda scope, part="id": {"scope": scope, "split": "test", "part": part}  # noqa: E731
    assert sl.scene_part(test({"visual": 40, "physical": 60}), ranges) == "id"
    assert sl.scene_part(test({"visual": 5, "physical": 60}, "heldout"), ranges) == "out"
    assert sl.scene_part(test({"visual": 5, "physical": 80}, "heldout"), ranges) == "out"  # 80 không thuộc phần nào
    assert sl.scene_part({"scope": {"visual": 5}, "split": "test"}, ranges) == "id"  # Final Test cũ: cả bộ test
    dev = lambda scope: {"scope": scope, "split": "dev"}  # noqa: E731
    gap = {"visual": 5.0, "spatial": 5.0, "physical": 5.0}
    assert sl.scene_part(dev({"visual": 20, "physical": 40}), ranges, gap) == "out"
    assert sl.scene_part(dev({"visual": 27}), ranges, gap) is None  # khoảng đệm
    assert sl.scene_part(dev({"visual": 12}), ranges, gap) is None  # sát vùng Final Test


def _layout(i, suite, split="dev", **scope):
    return {"id": f"{suite}-{split}-{i}", "suite": suite, "split": split, "seed": 1_000_000 + i, "feasible": True,
            "front": ["a", "b"], "items": {}, "bin": [1, 1], "target": "a",
            "scope": {"visual": 50.0, "spatial": 50.0, "geometry": None, "physical": 50.0, **scope}}


def test_noise_is_drawn_per_part_on_saved_layouts():
    """spec 009: lighting / mass / friction rút lúc đánh giá; vị trí / độ chật lấy từ bố cục đã lưu."""
    ranges = {"visual": [30, 70], "spatial": [30, 70], "physical": [30, 70]}
    gap = {g: 5.0 for g in ranges}
    nominal = _layout(0, "E07")
    for i in range(50):
        t = sl.noisy_trial({**nominal, "id": f"E07-dev-{i}"}, "E07", "ood", ranges, gap)
        assert 15 <= t["scope"]["visual"] < 25 or 75 < t["scope"]["visual"] <= 85
        assert 30 <= t["scope"]["physical"] <= 70 and sl.scene_part(t, ranges, gap) == "out"
        t = sl.noisy_trial({**nominal, "id": f"E07-dev-{i}"}, "E07", "id", ranges, gap)
        assert 30 <= t["scope"]["visual"] <= 70 and sl.scene_part(t, ranges, gap) == "id"
    t = sl.noisy_trial(nominal, "E08", "heldout", ranges, gap)
    assert t["scope"]["physical"] < 10 or t["scope"]["physical"] > 90
    assert sl.noisy_trial(nominal, "E07", "id", ranges, gap) == sl.noisy_trial(nominal, "E07", "id", ranges, gap)
    # vị trí nằm trong bố cục: E02 OOD chỉ dùng bố cục có độ lệch đã lưu trong vùng OOD
    assert sl.noisy_trial(nominal, "E02", "ood", ranges, gap) is None
    assert sl.noisy_trial(_layout(1, "E02", spatial_jitter=20.0), "E02", "ood", ranges, gap)["scope"]["spatial_jitter"] == 20.0
    assert sl.noisy_trial(_layout(2, "E02", spatial_jitter=20.0), "E07", "id", ranges, gap) is None  # độ lệch 20 ngoài khoảng
    assert sl.noisy_trial({**nominal, "front": ["a"]}, "E09", "id", ranges, gap) is None


def test_plan_noisy_shares_layouts_and_draws_e01_within_train_ranges():
    ranges = {"visual": [30, 70], "spatial": [30, 70], "physical": [30, 70]}
    layouts = [_layout(i, "E07") for i in range(5)] + [_layout(9, "E02", spatial_jitter=80.0)]
    e01 = [_layout(i, "E01") for i in range(3)]
    p = sl.plan_noisy(layouts + e01, {"id:E07:E07-dev-0"}, ranges, None,
                      {"E01": 2, "E07": 10, "E09": 3}, {"E07": 4, "E02": 4, "E09": 4}, "dev")
    assert p["take"] == {"E01": 2, "E07": 7, "E09": 3} and p["short"] == {"E07": 7}  # 8 bố cục hợp, 1 đã dùng
    more = sl.plan_noisy(layouts + e01, set(), ranges, None, {"E01": 10}, None, "dev")
    assert more["take"] == {"E01": 8}  # 3 kịch bản E01 + 5 bố cục E07 ở vị trí chuẩn; bố cục E02 (độ lệch 80) không dùng
    assert all(sl.scene_part(t, ranges) == "id" for t in more["trials"])
    assert any(t["scope"]["visual"] != 50.0 for t in more["trials"])
    assert p["take_out"] == {"E07": 4, "E02": 1} and p["short_out"] == {"E02": 1, "E09": 0}
    e01_rows = [t for t in p["trials"] if t["suite"] == "E01"]
    assert all(t["id"].startswith("id:E01:") and sl.scene_part(t, ranges) == "id" for t in e01_rows)
    assert len({t["id"] for t in p["trials"]}) == len(p["trials"])


# ------------------------------------------------------------------ spec 009: phiên bản chấm (T003)
def test_runs_with_different_scoring_versions_are_never_pooled():
    r1 = run("r1", {"E01": 2}, "2026-12-01T10:00")
    r2 = run("r2", {"E01": 2}, "2026-12-01T11:00", kind="extend")
    t1 = [trial("E01-dev-0", "E01", False), trial("E01-dev-1", "E01", False)]  # không có fc_version → fc-v1
    t2 = [{**trial("E01-dev-2", "E01", True), "fc_version": "fc-v2"},
          {**trial("E01-dev-3", "E01", True), "fc_version": "fc-v2"}]
    out = sl.pool([r1, r2], {"r1": t1, "r2": t2}, KEY)
    e01 = next(s for s in out["suites"] if s["suite"] == "E01")
    assert (e01["k"], e01["n"]) == (2, 2)
    assert out["scoring_version"] == "fc-v2"
    ex = out["excluded_runs"]
    assert [e["run_id"] for e in ex] == ["r1"] and ex[0]["reason"] == "khác phiên bản chấm"
    assert ex[0]["mismatch"] == {"scoring_version": ["fc-v1", "fc-v2"]}
    assert sl.scoring_version({}) == "fc-v1"


# ------------------------------------------------------------------ spec 009: chỉ số (T011, T022, T049)
import json  # noqa: E402
import shutil  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402

_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_ROOT / "apps" / "Training-Management-Server" / "scripts"))
import shelf_local_fc as lfc  # noqa: E402
import shelf_local_rescore as rs  # noqa: E402


def _v2_fixture(tmp_path):
    shutil.copy(_ROOT / "tests" / "fixtures" / "shelf_local_009" / "trials_v1.jsonl", tmp_path / "t.jsonl")
    rs.main(["--runs-dir", str(tmp_path)])
    return [json.loads(line) for line in (tmp_path / "t.fc-v2.jsonl").read_text(encoding="utf-8").splitlines()]


def test_funnel_handover_and_side_effects_on_rescored_fixture(tmp_path, capsys):
    rows = _v2_fixture(tmp_path)
    capsys.readouterr()
    f = {s["key"]: (s["k"], s["n"]) for s in sl.funnel_v2(rows)}
    assert f == {"reached": (6, 6), "closed": (6, 6), "held": (4, 6), "lifted": (2, 6), "handover": (2, 6)}
    h = sl.handover_rate(rows)
    assert (h["k"], h["n"]) == (2, 6) and h["in_range_measured"] is False and (h["lo"], h["hi"]) == wilson(2, 6)
    assert (h["by_suite"]["E08"]["k"], h["by_suite"]["E08"]["n"]) == (2, 2)
    se = sl.side_effect_rates(rows)
    assert se["FC04"] == {"k": 3, "n": 6, "role": "warning"} and se["FC06"]["role"] == "failure"
    assert sl.timing_summary(rows)["wall_s_median"] is not None
    assert sl.grasp_offset_mm(rows) is None and sl.controller_after_handover(rows) is None  # chưa đo
    assert sl.handover_rate([{"scenario": "a", "success": True}]) is None  # bản ghi cũ: không suy ra


def test_tote_not_run_left_out_of_success_n_but_kept_for_handover():
    key = {**KEY}
    r1 = run("r1", {"E01": 2}, "2026-12-01T10:00")
    t = [{**trial("E01-dev-0", "E01", True), "fc_version": "fc-v2", "handover": {"ok": True}},
         {**trial("E01-dev-1", "E01", False), "fc_version": "fc-v2", "handover": {"ok": True}, "tote": "not run",
          "stage": "handover"}]
    out = sl.pool([r1], {"r1": t}, key)
    e01 = next(s for s in out["suites"] if s["suite"] == "E01")
    assert (e01["k"], e01["n"]) == (1, 1)
    assert (out["handover"]["k"], out["handover"]["n"]) == (2, 2)


def test_grasp_offset_and_controller_after_good_handover():
    q = (0.7071068, 0.0, 0.7071068, 0.0)
    tel = {"t": [0.0, 0.1, 0.2], "grip_cmd": [0.08, 0.0, 0.0], "tip_in_shelf": [True, True, True],
           "tip_pos": [[0.6, 0.0, 0.8]] * 3, "tip_quat": [q] * 3, "target_pos": [[0.6, 0.0, 0.81]] * 3}
    rows = [{"scenario": "a", "telemetry": tel, "handover": {"in_range": True}, "target_in_tote": True},
            {"scenario": "b", "telemetry": tel, "handover": {"in_range": True}, "target_in_tote": False},
            {"scenario": "c", "handover": {"in_range": False}, "target_in_tote": True}]
    g = sl.grasp_offset_mm(rows)
    assert g["n"] == 2 and g["median"] == pytest.approx(10.0, abs=0.01)
    c = sl.controller_after_handover(rows)
    assert (c["k"], c["n"]) == (1, 2) and c["expert"] == {"k": 1707, "n": 1750}


def test_should_stop_rule_and_no_fc04_in_it():
    assert lfc.should_stop(0, 10, 10, 0.8) is True and round(lfc.wilson_upper(0, 10), 3) == 0.278
    assert lfc.should_stop(7, 10, 10, 0.8) is False
    assert lfc.should_stop(0, 9, 10, 0.8) is False  # chỉ xét ở cuối vòng
    import inspect
    src = inspect.getsource(lfc.should_stop) + inspect.getsource(lfc.wilson_upper)
    assert "FC04" not in src.split('"""')[-1] and "warnings" not in src.split('"""')[-1]


def test_stopped_suite_counts_as_fail_but_pooled_state_stays_incomplete():
    r1 = run("r1", {"E02": 20}, "2026-12-01T10:00")
    t = [trial(f"E02-dev-{i}", "E02", False) for i in range(10)]
    t.append({"suite_stop": "E02", "k": 0, "n": 10, "upper": 0.278, "threshold": 0.8})
    out = sl.pool([r1], {"r1": t}, KEY)
    e02 = next(s for s in out["suites"] if s["suite"] == "E02")
    assert e02["state"] == "incomplete" and e02["state"] not in ("weak", "strong")
    st = sl.stopped_suites(t)
    assert st == [{"suite": "E02", "k": 0, "n": 10, "upper": 0.278, "threshold": 0.8, "status": "Không đạt",
                   "note": "dừng sớm sau 10 lần (cận trên Wilson 28% < ngưỡng)"}]

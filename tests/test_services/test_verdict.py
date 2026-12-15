"""Kết luận một lần kiểm (src/services/verdict.py): hàm thuần, test bằng bản ghi seed giả."""
import pytest

from src.models.check_flow import BUILTIN_TEST_FLOWS, SimStage, TestFlow
from src.services.verdict import Gate2Evidence, judge, sim_progress

STD = BUILTIN_TEST_FLOWS["standard"]
QUICK = BUILTIN_TEST_FLOWS["quick"]


def recs(pattern: str, start: int = 100000) -> list[dict]:
    """'PPF.' → seed start, start+1, ...: P đạt, F hỏng (dấu chấm bỏ qua)."""
    out, i = [], 0
    for ch in pattern:
        if ch == ".":
            continue
        out.append({"seed": start + i, "success": ch == "P"})
        i += 1
    return out


def step(v, key):
    return next(s for s in v.steps if s.key == key)


def test_gate1_running_then_fail_blocks_everything():
    assert judge(STD, None).status == "running"
    v = judge(STD, "fail")
    assert v.status == "not_ready"
    assert step(v, "sim").status == "not_run" and step(v, "gate2").status == "not_run"


def test_sim_stops_at_the_11th_failure_with_40_of_50():
    ten = judge(STD, "pass", recs("F" * 10))
    assert ten.status == "running" and ten.sim.fails_left == 0
    v = judge(STD, "pass", recs("F" * 11))
    assert v.status == "not_ready"
    assert v.sim.stopped_early and v.sim.done == 11
    assert "dừng sớm sau 11/50" in step(v, "sim").summary


def test_jetson_case_0_of_50_stops_at_11():
    # checkpoint 48/50 trong sim nhưng 0/50 trên Jetson: nếu kiểm tra trên thiết bị có dừng sớm thì cũng dừng ở lượt 11
    p = sim_progress(STD.sim, recs("F" * 11))
    assert p.decided == "fail" and p.done == 11


def test_running_shows_fails_left():
    v = judge(STD, "pass", recs("PPFPPFP"))
    assert v.status == "running"
    assert v.sim.passed == 5 and v.sim.failed == 2 and v.sim.fails_left == 8
    assert v.headline == "Đang chạy sim: lượt 8/50"


def test_only_the_rule_seeds_count_once_each():
    other = [{"seed": 5, "success": False}] * 20                     # ngoài dải seed của quy trình
    dup = [{"seed": 100000, "success": False}, {"seed": 100000, "success": True}]  # chạy lại: giữ bản sau cùng
    p = sim_progress(STD.sim, other + dup)
    assert p.done == 1 and p.passed == 1


def test_sim_died_with_missing_episodes_needs_evidence():
    v = judge(STD, "pass", recs("P" * 30), sim_finished=True)
    assert v.status == "needs_evidence"
    assert step(v, "sim").status == "warn"


def test_quick_rule_never_says_ready():
    v = judge(QUICK, "pass", recs("P" * 10), sim_finished=True)
    assert v.status == "needs_evidence"
    assert step(v, "gate2").status == "not_run"
    assert judge(QUICK, "pass", recs("FFF")).status == "not_ready"  # 10 lượt cần 8: lượt hỏng thứ 3 là dừng


def full_sim():
    return recs("P" * 48 + "FF")


def test_ready_needs_gate2_on_the_jetson():
    assert judge(STD, "pass", full_sim(), True).status == "running"  # kiểm tra trên thiết bị chưa có kết quả
    v = judge(STD, "pass", full_sim(), True, Gate2Evidence("done", n=50, k=47, p95_ms=121))
    assert v.status == "ready"
    assert [s.status for s in v.steps] == ["pass", "pass", "pass"]


def test_no_jetson_is_not_a_pass():
    v = judge(STD, "pass", full_sim(), True, Gate2Evidence("unavailable"))
    assert v.status == "needs_evidence"
    assert step(v, "gate2").status == "unavailable"


@pytest.mark.parametrize("ev,status", [
    (Gate2Evidence("done", n=50, k=0, p95_ms=121), "not_ready"),     # trường hợp thật: 0/50 trên Jetson
    (Gate2Evidence("done", n=50, k=47, p95_ms=250), "not_ready"),    # quá chậm
    (Gate2Evidence("done", n=50, k=41, p95_ms=121), "needs_evidence"),  # 82% nhưng cận dưới Wilson < 80%
    (Gate2Evidence("done", n=50, k=47, p95_ms=None), "needs_evidence"),  # không ghi độ trễ
    (Gate2Evidence("done", n=20, k=20, p95_ms=100), "needs_evidence"),   # chưa đủ lượt
])
def test_gate2_outcomes(ev, status):
    assert judge(STD, "pass", full_sim(), True, ev).status == status


def test_gate1_warning_is_carried_to_the_reviewer():
    v = judge(STD, "warn", full_sim(), True, Gate2Evidence("done", n=50, k=47, p95_ms=121))
    assert v.status == "ready"
    assert any("cảnh báo" in r for r in v.reasons)


def test_verdict_records_the_rule_set_used():
    v = judge(STD, "fail")
    assert (v.test_flow_id, v.test_flow_version) == ("standard", 1)


def test_rule_set_rejects_impossible_threshold():
    with pytest.raises(ValueError):
        SimStage(episodes=10, min_pass=11)


def test_edited_thresholds_change_the_stop_point():
    strict = TestFlow(**{**STD.model_dump(), "id": "strict", "sim": {**STD.sim.model_dump(), "min_pass": 45}})
    assert judge(strict, "pass", recs("F" * 6)).sim.stopped_early        # cho phép 5 lượt hỏng
    assert judge(STD, "pass", recs("F" * 6)).status == "running"

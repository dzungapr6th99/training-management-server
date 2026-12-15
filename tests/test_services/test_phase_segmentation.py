"""Phân khâu dataset theo sự kiện đóng kẹp, hồ sơ khâu và kế hoạch lấy mẫu (spec 009 US2, T031/T032/T066)."""

from __future__ import annotations

import json
import time

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from src.services import shelf_local_phases as ph

CLOSES, LENGTHS = (59, 55, 66), (140, 136, 154)
GRIP_OPEN, GRIP_CLOSED = 0.08, 0.0
ARM = [0.0, 0.0, 0.0, -1.5, 0.0, 1.5, 0.7]  # 7 khớp tay giữ nguyên; action[7] là lệnh kẹp


@pytest.fixture
def tiny(tmp_path):
    """Dataset LeRobot v3 nhỏ sinh tại chỗ: episode e đóng kẹp (0,08 → 0) tại khung CLOSES[e]."""
    d = tmp_path / "tiny_lerobot"
    (d / "meta").mkdir(parents=True)
    (d / "data" / "chunk-000").mkdir(parents=True)
    (d / "meta" / "info.json").write_text(json.dumps(
        {"codebase_version": "v3.0", "fps": 30, "total_episodes": len(LENGTHS), "total_frames": sum(LENGTHS)}))
    ep, fr, act = [], [], []
    for e, (c, n) in enumerate(zip(CLOSES, LENGTHS)):
        for i in range(n):
            ep.append(e)
            fr.append(i)
            act.append([*ARM, GRIP_OPEN if i < c else GRIP_CLOSED])
    pq.write_table(pa.table({
        "episode_index": pa.array(ep, pa.int64()),
        "frame_index": pa.array(fr, pa.int64()),
        "action": pa.array(act, pa.list_(pa.float32(), 8)),
    }), d / "data" / "chunk-000" / "file-000.parquet")
    return d


def test_segment_tiny_dataset(tiny, tmp_path):
    seg = ph.segment(tiny, tmp_path / "cache")
    assert seg["method"] == "gripper-event-v1" and seg["fps"] == 30
    for e, c, n in zip(seg["episodes"], CLOSES, LENGTHS):
        assert e["found"] and e["reach"] == [0, c] and e["squeeze"] == [c, c + 15] and e["extract"] == [c + 15, n]
    assert not (tiny / "phases.json").exists() and (tmp_path / "cache" / "tiny_lerobot.json").is_file()


def test_episode_without_close_is_not_found():
    e = ph.segment_episode(np.full(50, 0.08))
    assert e == {"length": 50, "found": False, "reach": None, "squeeze": None, "extract": None}


def test_cache_reused_and_rebuilt_on_info_change(tiny, tmp_path):
    cache = tmp_path / "cache"
    ph.segment(tiny, cache)
    f = cache / "tiny_lerobot.json"
    j = json.loads(f.read_text())
    j["marker"] = "cached"
    f.write_text(json.dumps(j))
    assert ph.segment(tiny, cache).get("marker") == "cached"
    info = json.loads((tiny / "meta" / "info.json").read_text())
    info["note"] = "changed"
    (tiny / "meta" / "info.json").write_text(json.dumps(info))
    assert "marker" not in ph.segment(tiny, cache)


def test_warm_cache_preview_is_fast(tiny, tmp_path):
    ph.segment(tiny, tmp_path / "c")
    t = time.perf_counter()
    ph.summary(ph.segment(tiny, tmp_path / "c"))
    assert time.perf_counter() - t < 1.0


def test_profile_shares_and_durations(tiny):
    seg = ph.segment(tiny)
    prof = {r["phase"]: r for r in ph.profile(seg)}
    total = sum(LENGTHS)
    assert prof["squeeze"]["frame_share"] == round(45 / total, 4)
    assert prof["reach"]["frame_share"] == round(sum(CLOSES) / total, 4)
    assert prof["squeeze"]["duration_s"] == {"median": 0.5, "p5": 0.5, "p95": 0.5, "n": 3}
    assert prof["reach"]["duration_s"]["median"] == round(59 / 30, 3)


def _seg(f_reach, f_squeeze, n=1000):
    """Một episode giả có phần khung reach / squeeze đã biết."""
    c, s = round(n * f_reach), round(n * (f_reach + f_squeeze))
    return {"fps": 30, "method": ph.METHOD, "episodes": [
        {"episode_index": 0, "length": n, "found": True, "reach": [0, c], "squeeze": [c, s], "extract": [s, n]}]}


def test_single_target_reduces_to_note_formula():
    k, capped = ph.repeat_factors({"reach": 0.42, "squeeze": 0.104, "extract": 0.476}, {"squeeze": 0.30})
    assert k["squeeze"] == pytest.approx(0.30 * (1 - 0.104) / (0.104 * (1 - 0.30)), abs=1e-3)
    assert k["squeeze"] == pytest.approx(3.69, abs=0.01) and capped == []


def test_two_targets_reach_both_shares():
    p = ph.sampling_plan(_seg(0.42, 0.104), None, {"squeeze": 0.30, "extract": 0.40}, chunk_size=0)
    assert p["shares_after"]["squeeze"] == pytest.approx(0.30, abs=0.02)
    assert p["shares_after"]["extract"] == pytest.approx(0.40, abs=0.02)


def test_target_errors():
    shares = {"reach": 0.4, "squeeze": 0.1, "extract": 0.5}
    for bad in ({"squeeze": 0.0}, {"squeeze": 1.0}, {"squeeze": 0.6, "extract": 0.5},
                {"reach": 0.2, "squeeze": 0.2, "extract": 0.2}, {"grasp": 0.3}):
        with pytest.raises(ValueError):
            ph.repeat_factors(shares, bad)


def test_cap_at_five():
    k, capped = ph.repeat_factors({"reach": 0.49, "squeeze": 0.02, "extract": 0.49}, {"squeeze": 0.5})
    assert k["squeeze"] == 5.0 and capped == ["squeeze"]


def test_lead_in_is_min_of_chunk_and_phase_length_and_reported_separately(tiny):
    seg = ph.segment(tiny)
    p = ph.sampling_plan(seg, None, {"squeeze": 0.30}, chunk_size=100, steps=100, batch_size=8)
    assert p["lead_in_frames"] == {"squeeze": 15}
    assert ph.sampling_plan(seg, None, {"squeeze": 0.30}, chunk_size=10)["lead_in_frames"] == {"squeeze": 10}
    assert p["lead_in_share"] > 0 and abs(sum(p["shares_after"].values()) - 1) < 1e-3  # lead-in đếm vào khâu thật
    ep0 = p["episodes"][0]
    assert ep0["lead_in"] == {"squeeze": [44, 59]} and [44, 74, p["k"]["squeeze"]] in ep0["weights"]


def test_lead_in_clipped_at_episode_start():
    seg = {"fps": 30, "method": ph.METHOD, "episodes": [
        {"episode_index": 0, "length": 40, "found": True, "reach": [0, 5], "squeeze": [5, 20], "extract": [20, 40]}]}
    p = ph.sampling_plan(seg, None, {"squeeze": 0.4}, chunk_size=100)
    assert p["episodes"][0]["lead_in"] == {"squeeze": [0, 5]}


def test_passes_warning_and_suggested_steps(tiny):
    seg = ph.segment(tiny)
    p = ph.sampling_plan(seg, None, {"squeeze": 0.30}, chunk_size=100, steps=10, batch_size=8)
    assert p["passes_outside_boost"] < 2 and p["suggested_steps"] % 1000 == 0
    assert any("lượt" in w for w in p["warnings"])
    big = ph.sampling_plan(seg, None, {"squeeze": 0.30}, chunk_size=100, steps=100000, batch_size=8)
    assert big["suggested_steps"] is None


def test_not_found_episode_keeps_weight_one():
    seg = _seg(0.42, 0.104)
    seg["episodes"].append({"episode_index": 1, "length": 100, "found": False, "reach": None, "squeeze": None,
                            "extract": None})
    p = ph.sampling_plan(seg, None, {"squeeze": 0.3}, chunk_size=0)
    assert next(e for e in p["episodes"] if e["episode_index"] == 1)["weights"] == []

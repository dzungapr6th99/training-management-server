"""Sampler cân khâu (spec 009 US2, T033): mỗi khung ít nhất một lần, không lặp trong cửa sổ batch, tỉ lệ đúng kế hoạch,
tất định theo (seed, epoch), resume đúng chỗ."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "apps" / "Training-Management-Server" / "scripts"))
from phase_sampler import PhaseBalancedSampler  # noqa: E402

from src.services import shelf_local_phases as ph  # noqa: E402

LENGTHS, CLOSES = (140, 136, 154), (59, 55, 66)
FROM = [0, 140, 276]
TO = [140, 276, 430]


def plan(k=3.69, chunk=0):
    seg = {"fps": 30, "method": ph.METHOD, "episodes": [
        {"episode_index": i, "length": n, "found": True, "reach": [0, c], "squeeze": [c, c + 15],
         "extract": [c + 15, n]} for i, (n, c) in enumerate(zip(LENGTHS, CLOSES))]}
    p = ph.sampling_plan(seg, None, {"squeeze": 0.30}, chunk_size=chunk, batch_size=8)
    for e in p["episodes"]:  # k cố định để kiểm tra đúng con số trong spec
        e["weights"] = [[a, b, k] for a, b, _ in e["weights"]]
    p["k"] = {"squeeze": k}
    return p


def make(seed=0, k=3.69):
    return PhaseBalancedSampler(FROM, TO, shuffle=True, seed=seed, plan=plan(k), batch_size=8)


def test_every_frame_at_least_once_and_len_is_expanded():
    s = make()
    order = s.epoch_order(0)
    assert set(order) == set(range(430)) and len(s) == len(order)
    assert len(order) > 430


def test_no_repeat_within_batch_window():
    s = make()
    for epoch in range(3):
        order = s.epoch_order(epoch)
        for i in range(len(order)):
            window = order[i:i + 8]
            assert len(window) == len(set(window)), (epoch, i)
    assert s.repair_failures == 0


def test_achieved_share_close_to_plan():
    p = plan()
    s = PhaseBalancedSampler(FROM, TO, shuffle=True, seed=1, plan=p, batch_size=8)
    squeeze = {FROM[i] + f for i, c in enumerate(CLOSES) for f in range(c, c + 15)}
    shares = []
    for epoch in range(10):
        o = s.epoch_order(epoch)
        shares.append(sum(1 for x in o if x in squeeze) / len(o))
    planned = 3.69 * 45 / (3.69 * 45 + (430 - 45))
    assert sum(shares) / len(shares) == pytest.approx(planned, abs=0.02)
    rep = s.report(steps=200, batch_size=8)
    assert rep["achieved_run"]["squeeze"] == pytest.approx(planned, abs=0.02)
    assert set(rep["achieved_epoch1"]) == {"reach", "squeeze", "extract", "lead_in_share"}


def test_deterministic_per_seed_and_epoch():
    assert make(seed=3).epoch_order(2) == make(seed=3).epoch_order(2)
    assert make(seed=3).epoch_order(2) != make(seed=4).epoch_order(2)
    a = make(seed=3)
    assert list(iter(a)) == make(seed=3).epoch_order(0) and list(iter(a)) == make(seed=3).epoch_order(1)


def test_state_dict_resume_at_offset():
    a = make(seed=5)
    a.load_state_dict({"epoch": 2, "start_index": 17})
    assert a.state_dict() == {"epoch": 2, "start_index": 17}
    assert list(iter(a)) == make(seed=5).epoch_order(2)[17:]
    assert a.state_dict() == {"epoch": 3, "start_index": 0}


def test_episode_subset_and_relative_indices():
    rel = {i: i - 140 for i in range(140, 276)}
    s = PhaseBalancedSampler(FROM, TO, episode_indices_to_use=[1], shuffle=True, seed=0, plan=plan(),
                             batch_size=8, absolute_to_relative_idx=rel)
    assert set(s.epoch_order(0)) == set(range(136))

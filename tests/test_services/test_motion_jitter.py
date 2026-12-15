"""Shake metrics of executed arm targets (scripts/motion_jitter.py): a smooth reach vs a policy that dithers per chunk."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "apps" / "Training-Management-Server" / "scripts"))

from motion_jitter import motion_jitter  # noqa: E402

EXEC = 10


def _starts(n: int) -> list[bool]:
    return [i % EXEC == 0 for i in range(n)]


def test_a_smooth_reach_split_in_chunks_reads_as_smooth():
    t = np.linspace(0, 1, 120)[:, None]
    q = 0.5 * (1 - np.cos(np.pi * t)) * np.array([[0.4, -0.2, 0.3, 0.1, 0.0, 0.2, -0.1]])
    m = motion_jitter(q, _starts(len(q)))
    assert 0.8 < m["chunk_jump_ratio"] < 1.25
    assert m["reversals_per_s"] == 0


def test_chunks_that_restart_off_course_read_as_shaking():
    """Each chunk creeps toward the goal, then the next one starts back where the previous began: the arm steps back
    and forth at the chunk rate and goes nowhere, like the E01 timeouts."""
    rng = np.random.default_rng(0)
    q, base = [], np.zeros(7)
    for _ in range(12):
        start = base + rng.normal(0, 0.03, 7)  # the new chunk starts a few degrees off the last target
        for j in range(EXEC):
            q.append(start + 0.002 * j)
    m = motion_jitter(np.array(q), _starts(len(q)))
    assert m["chunk_jump_ratio"] > 5
    assert m["reversals_per_s"] > 1


def test_too_short_to_say():
    assert motion_jitter(np.zeros((2, 7)), [True, False]) == {}


def test_blend_fades_from_the_old_plan_into_the_new_one():
    from chunk_smoothing import blend

    old_tail = np.zeros((6, 2))
    new = np.ones((10, 2))
    out = blend(new, old_tail, 5)
    assert np.allclose(out[:5, 0], [1 / 6, 2 / 6, 3 / 6, 4 / 6, 5 / 6])
    assert np.allclose(out[5:], 1)
    assert np.allclose(blend(new, None, 5), new)


def test_ensemble_averages_every_chunk_that_covers_the_step():
    from chunk_smoothing import Ensemble

    ens = Ensemble(k=0.0)  # equal weights
    a = ens.step(0, np.array([[0.0], [0.0], [0.0]]))
    b = ens.step(1, np.array([[3.0], [3.0], [3.0]]))  # step 1: chunk 0 row 1 (0) and chunk 1 row 0 (3)
    c = ens.step(3, np.array([[9.0], [9.0], [9.0]]))  # step 3: chunk 0 has ended; chunk 1 row 2 (3) and chunk 3 row 0
    assert a[0] == 0 and b[0] == 1.5 and c[0] == 6
    assert [s for s, _ in ens.hist] == [3]  # chunk 1 covered steps 1-3 only: nothing left for step 4


def test_jitter_of_a_dithering_policy_drops_after_smoothing():
    from chunk_smoothing import blend

    rng = np.random.default_rng(1)
    chunks = [np.linspace(0, 0.03, 16)[:, None] * np.ones(7) + rng.normal(0, 0.03, 7) for _ in range(12)]
    raw, smooth, prev = [], [], None
    for c in chunks:
        raw.extend(c[:EXEC])
        smooth.extend(blend(c[:EXEC], prev, 5))
        prev = c[EXEC:]
    assert motion_jitter(np.array(smooth), _starts(len(smooth)))["chunk_jump_ratio"] < \
        motion_jitter(np.array(raw), _starts(len(raw)))["chunk_jump_ratio"]

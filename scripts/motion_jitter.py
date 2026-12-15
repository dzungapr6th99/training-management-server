"""How shaky the arm targets a policy sent were, from the joint targets it executed (one per 30 Hz control step).

Measures the "Parkinson" look of a chunked policy that re-plans every few steps: each new chunk starts somewhere a little
different from where the last one was heading (fresh flow-matching noise picks another mode, or a regression averages
two), so the arm steps back and forth at the chunk rate instead of moving through. Numpy only, so the sim and the tests
share it.

    chunk_jump_ratio  median step size at chunk boundaries / median step size inside chunks; a smooth policy is ~1
    reversals_per_s   steps where the arm turns back (consecutive steps point > 120 degrees apart), per second

Expert demonstrations (shelf_local_pool2000, cut in 10-step chunks) read 0.97 and 0 at the median.
"""
from __future__ import annotations

import numpy as np

MOVING_RAD = 1e-3  # a step smaller than this (about 0.06 degrees over all joints) is standing still, not a turn
TURN_COS = -0.5  # consecutive steps more than 120 degrees apart count as turning back


def motion_jitter(targets, chunk_starts, hz: float = 30.0) -> dict:
    """`targets`: (T, J) arm joint targets in the order executed; `chunk_starts`: T booleans, True on the first action
    of each chunk. Empty dict when there are too few steps to say anything."""
    q = np.asarray(targets, np.float64)
    if q.ndim != 2 or len(q) < 3:
        return {}
    starts = np.asarray(chunk_starts, bool)
    d = np.diff(q, axis=0)  # d[i] moves from target i to target i + 1
    step = np.linalg.norm(d, axis=1)
    boundary = starts[1:]  # step i ends on a chunk's first target
    out: dict = {}
    inner = step[~boundary & (step > MOVING_RAD)]
    edge = step[boundary]
    if len(inner) and len(edge):
        out["chunk_jump_ratio"] = round(float(np.median(edge) / np.median(inner)), 2)
    a, b = d[:-1], d[1:]
    moving = (step[:-1] > MOVING_RAD) & (step[1:] > MOVING_RAD)
    cos = np.einsum("ij,ij->i", a, b) / np.maximum(step[:-1] * step[1:], 1e-12)
    out["reversals_per_s"] = round(float(np.sum(moving & (cos < TURN_COS)) * hz / len(q)), 2)
    return out

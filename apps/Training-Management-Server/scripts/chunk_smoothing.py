"""Smoothing the switch from one action chunk to the next (experiment for the E01 shake, motion_jitter.py measures it).

blend     keep re-planning every `exec_steps`, but fade the first `k` actions of a new chunk in from the old chunk's
          unexecuted tail (the actions the old chunk had planned for the same control steps).
ensemble  ACT's temporal ensembling: infer every control step, execute the weighted mean of every chunk's prediction
          for this step, weight exp(-k * i) with i = 0 for the oldest chunk.

Numpy only, so the sim and the tests share it.
"""
from __future__ import annotations

import numpy as np


def blend(todo, prev_tail, k: int) -> np.ndarray:
    """`todo`: the new chunk's actions to execute; `prev_tail`: the old chunk's actions after the ones it executed (None
    on the first chunk). Action j < k becomes (1 - w) * old + w * new with w = (j + 1) / (k + 1)."""
    out = np.array(todo, np.float64, copy=True)
    if prev_tail is None:
        return out
    n = min(int(k), len(prev_tail), len(out))
    for j in range(n):
        w = (j + 1) / (n + 1)
        out[j] = (1 - w) * np.asarray(prev_tail[j], np.float64) + w * out[j]
    return out


class Ensemble:
    """Temporal ensembling over chunks predicted one control step apart."""

    def __init__(self, k: float = 0.01):
        self.k = float(k)
        self.hist: list[tuple[int, np.ndarray]] = []

    def step(self, now: int, chunk) -> np.ndarray:
        """The action for control step `now`, given the chunk just predicted at `now` (its row 0 is for `now`)."""
        self.hist.append((now, np.asarray(chunk, np.float64)))
        preds = np.asarray([c[now - s] for s, c in self.hist if now - s < len(c)])
        w = np.exp(-self.k * np.arange(len(preds)))
        self.hist = [(s, c) for s, c in self.hist if now + 1 - s < len(c)]
        return (preds * w[:, None]).sum(0) / w.sum()

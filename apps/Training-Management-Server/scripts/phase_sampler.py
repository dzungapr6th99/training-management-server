"""Phase-balanced sampler for lerobot training (spec 009 US2, contracts/sim-and-train-scripts.md).

`PhaseBalancedSampler` takes lerobot 0.6.1 `EpisodeAwareSampler`'s constructor arguments plus `plan` (the
`phase_plan.json` the backend writes: per episode `weights: [[start, end, k], ...]` in frames from the episode start).
Each epoch it expands every frame into floor(k) copies plus one more with probability frac(k), seeded by
`(seed, epoch)`, shuffles, then repairs the order so that equal frames are at least `batch_size` positions apart (no
repeated frame inside any batch window). Same `(seed, epoch)` → same order; `state_dict` / `load_state_dict` resume at
an offset, as lerobot's sampler does.

Guarantees (tested in tests/test_services/test_phase_sampler.py): every used frame appears at least once per epoch;
no index repeats within any `batch_size` consecutive positions; deterministic per `(seed, epoch)`.

Pure numpy: no torch, so CI can test it without a GPU.
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

import numpy as np

PHASES = ("reach", "squeeze", "extract")


class PhaseBalancedSampler:
    def __init__(self, dataset_from_indices, dataset_to_indices, episode_indices_to_use: list | None = None,
                 drop_n_first_frames: int = 0, drop_n_last_frames: int = 0, shuffle: bool = True, seed: int = 0,
                 absolute_to_relative_idx: dict[int, int] | None = None, plan: dict[str, Any] | None = None,
                 batch_size: int | None = None):
        plan = plan or {}
        frm = np.asarray(dataset_from_indices, dtype=np.int64)
        to = np.asarray(dataset_to_indices, dtype=np.int64)
        used = np.arange(len(frm)) if episode_indices_to_use is None else np.asarray(episode_indices_to_use, np.int64)
        by_ep = {int(e["episode_index"]): e for e in plan.get("episodes") or []}
        frames, weights, offsets, eps = [], [], [], []
        for e in used:
            e = int(e)
            a, b = int(frm[e]) + drop_n_first_frames, int(to[e]) - drop_n_last_frames
            if b <= a:
                continue
            w = np.ones(b - a, dtype=float)
            for s, t, k in (by_ep.get(e) or {}).get("weights") or []:
                lo, hi = max(int(s) - drop_n_first_frames, 0), min(int(t) - drop_n_first_frames, b - a)
                if hi > lo:
                    w[lo:hi] = float(k)
            frames.append(np.arange(a, b, dtype=np.int64))
            weights.append(w)
            offsets.append(np.arange(b - a, dtype=np.int64) + drop_n_first_frames)
            eps.append(np.full(b - a, e, dtype=np.int64))
        if not frames:
            raise ValueError("no frames to sample")
        self._frames = np.concatenate(frames)
        self._weights = np.concatenate(weights)
        self._offset = np.concatenate(offsets)
        self._episode = np.concatenate(eps)
        self.plan = plan
        self.shuffle = shuffle
        self.seed = int(seed)
        self.batch_size = int(batch_size or plan.get("batch_size") or 1)
        self._abs_to_rel = absolute_to_relative_idx
        self._epoch = 0
        self._start_index = 0
        self.repair_failures = 0

    # ---------------------------------------------------------------- expansion
    def _rng(self, epoch: int) -> np.random.Generator:
        return np.random.default_rng(np.random.SeedSequence([self.seed, int(epoch)]))

    def _expand(self, epoch: int) -> np.ndarray:
        """Positions (into the frame table) of one epoch: expanded, shuffled, repaired (cached per epoch)."""
        cache = self.__dict__.setdefault("_cache", {})
        if epoch not in cache:
            if len(cache) >= 2:
                cache.pop(next(iter(cache)))
            cache[epoch] = self._build(epoch)
        return cache[epoch]

    def _build(self, epoch: int) -> np.ndarray:
        rng = self._rng(epoch)
        base = np.floor(self._weights).astype(np.int64)
        extra = (rng.random(len(self._weights)) < (self._weights - base)).astype(np.int64)
        copies = np.maximum(base + extra, 1)  # every frame at least once
        order = np.repeat(np.arange(len(self._weights)), copies)
        if self.shuffle:
            order = rng.permutation(order)
        return self._repair(order, self.batch_size)

    def _repair(self, order: np.ndarray, window: int) -> np.ndarray:
        """Swap forward so that equal values are at least `window` positions apart."""
        if window <= 1:
            return order
        order = order.copy()
        last: dict[int, int] = {}
        n = len(order)
        for i in range(n):
            v = int(order[i])
            if i - last.get(v, -window) < window:
                j = i + 1
                while j < n:
                    u = int(order[j])
                    if i - last.get(u, -window) >= window and u != v:
                        order[i], order[j] = order[j], order[i]
                        break
                    j += 1
                else:
                    self.repair_failures += 1
                v = int(order[i])
            last[v] = i
        return order

    # ---------------------------------------------------------------- sampler protocol
    def set_epoch(self, epoch: int) -> None:
        self._epoch = int(epoch)

    def state_dict(self) -> dict:
        return {"epoch": self._epoch, "start_index": self._start_index}

    def load_state_dict(self, state: dict) -> None:
        self._epoch = int(state["epoch"])
        self._start_index = int(state["start_index"])

    def _index(self, pos: int) -> int:
        a = int(self._frames[pos])
        return self._abs_to_rel[a] if self._abs_to_rel is not None else a

    def __iter__(self) -> Iterator[int]:
        epoch, start = self._epoch, self._start_index
        self._epoch += 1
        self._start_index = 0
        order = self._expand(epoch)
        return (self._index(int(p)) for p in order[start:])

    def __len__(self) -> int:
        return int(len(self._expand(self._epoch)))

    def epoch_order(self, epoch: int) -> list[int]:
        """Frame indices of one epoch (for tests and the phase report)."""
        return [self._index(int(p)) for p in self._expand(epoch)]

    # ---------------------------------------------------------------- report
    def _labels(self) -> tuple[np.ndarray, np.ndarray]:
        """Real phase of every frame (-1 = unknown) and whether it is a lead-in frame."""
        by_ep = {int(e["episode_index"]): e for e in self.plan.get("episodes") or []}
        phase = np.full(len(self._frames), -1, dtype=np.int64)
        lead = np.zeros(len(self._frames), dtype=bool)
        for e, info in by_ep.items():
            sel = np.flatnonzero(self._episode == e)
            if not len(sel):
                continue
            off = self._offset[sel]
            for i, p in enumerate(PHASES):
                b = (info.get("phases") or {}).get(p)
                if b:
                    phase[sel[(off >= b[0]) & (off < b[1])]] = i
            for b in (info.get("lead_in") or {}).values():
                lead[sel[(off >= b[0]) & (off < b[1])]] = True
        return phase, lead

    def report(self, steps: int, batch_size: int, max_epochs: int = 50) -> dict[str, Any]:
        """Planned vs achieved share by real phase (plus lead-in), for epoch 1 and for the run's `steps × batch`."""
        phase, lead = self._labels()

        def shares(orders: list[np.ndarray]) -> dict[str, float]:
            pos = np.concatenate(orders)
            ph = phase[pos]
            n = max(1, len(pos))
            out = {p: round(float((ph == i).sum()) / n, 4) for i, p in enumerate(PHASES)}
            out["lead_in_share"] = round(float(lead[pos].sum()) / n, 4)
            return out

        first = self._expand(0)
        need = max(1, int(steps) * int(batch_size))
        orders, seen, e = [first], len(first), 1
        while seen < need and e < max_epochs:
            o = self._expand(e)
            orders.append(o)
            seen += len(o)
            e += 1
        planned = dict(self.plan.get("shares_after") or {})
        planned["lead_in_share"] = self.plan.get("lead_in_share")
        return {"method": self.plan.get("method"), "planned": planned, "achieved_epoch1": shares([first]),
                "achieved_run": shares(orders), "epochs_counted": e, "samples": need,
                "expanded_len_epoch1": int(len(first)), "repair_failures": self.repair_failures}

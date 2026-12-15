"""Khâu của một lần gắp trong dữ liệu đã sinh và trong trial (spec 009 US2, US3).

Phân khâu `gripper-event-v1` (research R5): trên cột `action` của dataset LeRobot, khoảnh khắc đóng kẹp là khung đầu tiên
mà lệnh kẹp `action[7]` rơi từ > 0,01 xuống ≤ 0,01. reach = [0, c), squeeze = [c, c + 15), extract = [c + 15, hết). Không
có lần đóng → `found = false` (episode đó giữ trọng số 1 khi lấy mẫu).

Chỉ đọc dataset (stdlib + numpy + pyarrow), không ghi vào thư mục dataset: kết quả phân khâu lưu ở
`<data_root>/cache/phases/<dataset_id>.json`, khóa bằng hash của `meta/info.json`.

Lấy mẫu theo khâu (research R6, R7): k_i = s_i · F / ((1 − S) · f_i) giải chung cho mọi khâu được tăng (F = phần khung
của khâu không tăng, S = Σ s_i), trần 5; khung dẫn trước khâu (lead-in, L = min(chunk_size, độ dài trung vị của khâu))
nhận cùng trọng số. Tỉ lệ sau khi tăng đếm theo khâu thật của từng khung, lead-in báo thêm một dòng riêng.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

METHOD = "gripper-event-v1"
CLOSE_CMD_M = 0.01
SQUEEZE_FRAMES = 15
PHASES = ("reach", "squeeze", "extract")
K_CAP = 5.0
MIN_PASSES = 2.0
PHASE_NAMES = {"reach": "tiếp cận", "squeeze": "kẹp", "extract": "rút ra"}


# ------------------------------------------------------------------------------------------------ phân khâu
def _info_hash(dataset_dir: Path) -> str:
    return hashlib.sha256((dataset_dir / "meta" / "info.json").read_bytes()).hexdigest()


def _read_actions(dataset_dir: Path) -> dict[int, np.ndarray]:
    """Lệnh kẹp `action[7]` từng khung, theo episode (sắp theo frame_index)."""
    import pyarrow.parquet as pq

    files = sorted((dataset_dir / "data").rglob("*.parquet"))
    if not files:
        raise ValueError(f"dataset {dataset_dir.name} không có file parquet")
    eps: dict[int, list[tuple[int, float]]] = {}
    for f in files:
        t = pq.read_table(f, columns=["episode_index", "frame_index", "action"])
        ep = t.column("episode_index").to_numpy()
        fr = t.column("frame_index").to_numpy()
        act = t.column("action").combine_chunks()
        flat = act.flatten().to_numpy(zero_copy_only=False)
        width = len(flat) // max(1, len(ep))
        grip = flat.reshape(len(ep), width)[:, 7] if width > 7 else np.full(len(ep), np.nan)
        for e, i, g in zip(ep, fr, grip):
            eps.setdefault(int(e), []).append((int(i), float(g)))
    return {e: np.array([g for _, g in sorted(rows)]) for e, rows in eps.items()}


def segment_episode(grip: np.ndarray, squeeze_frames: int = SQUEEZE_FRAMES) -> dict[str, Any]:
    n = int(len(grip))
    close = next((i for i in range(1, n) if grip[i - 1] > CLOSE_CMD_M >= grip[i]), None)
    if close is None:
        return {"length": n, "found": False, "reach": None, "squeeze": None, "extract": None}
    s_end = min(n, close + squeeze_frames)
    return {"length": n, "found": True, "reach": [0, close], "squeeze": [close, s_end], "extract": [s_end, n]}


def segment(dataset_dir: Path | str, cache_dir: Path | str | None = None) -> dict[str, Any]:
    """Phân khâu mọi episode của dataset; dùng lại cache khi `meta/info.json` không đổi."""
    dataset_dir = Path(dataset_dir)
    h = _info_hash(dataset_dir)
    cache = Path(cache_dir) / f"{dataset_dir.name}.json" if cache_dir else None
    if cache and cache.is_file():
        try:
            old = json.loads(cache.read_text(encoding="utf-8"))
            if old.get("info_hash") == h and old.get("method") == METHOD:
                return old
        except ValueError:
            pass
    info = json.loads((dataset_dir / "meta" / "info.json").read_text(encoding="utf-8"))
    grips = _read_actions(dataset_dir)
    seg = {"dataset_id": dataset_dir.name, "info_hash": h, "method": METHOD, "close_cmd_m": CLOSE_CMD_M,
           "squeeze_frames": SQUEEZE_FRAMES, "fps": float(info.get("fps") or 30),
           "episodes": [{"episode_index": e, **segment_episode(g)} for e, g in sorted(grips.items())]}
    if cache:
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text(json.dumps(seg), encoding="utf-8")
    return seg


def _select(seg: dict[str, Any], episodes: list[int] | None) -> list[dict[str, Any]]:
    want = set(episodes) if episodes is not None else None
    return [e for e in seg["episodes"] if want is None or e["episode_index"] in want]


def _q(xs: list[float], q: float) -> float:
    return float(np.quantile(np.asarray(xs, float), q))


def _len(e: dict[str, Any], p: str) -> int:
    a, b = e[p]
    return int(b) - int(a)


# ------------------------------------------------------------------------------------------------ hồ sơ khâu
def profile(seg: dict[str, Any], episodes: list[int] | None = None) -> list[dict[str, Any]]:
    """Mỗi khâu: phần khung (trên các episode phân được) và thời lượng (giây) median / p5 / p95 / n."""
    rows = [e for e in _select(seg, episodes) if e.get("found")]
    fps = float(seg.get("fps") or 30)
    total = sum(e["length"] for e in rows)
    out = []
    for p in PHASES:
        lens = [_len(e, p) for e in rows]
        secs = [n / fps for n in lens]
        out.append({"phase": p, "frame_share": round(sum(lens) / total, 4) if total else None,
                    "duration_s": ({"median": round(_q(secs, 0.5), 3), "p5": round(_q(secs, 0.05), 3),
                                    "p95": round(_q(secs, 0.95), 3), "n": len(secs)} if secs else {"n": 0})})
    return out


def summary(seg: dict[str, Any], episodes: list[int] | None = None) -> dict[str, Any]:
    rows = _select(seg, episodes)
    return {"method": seg["method"], "found": sum(1 for e in rows if e.get("found")), "total": len(rows),
            "not_found_episodes": [e["episode_index"] for e in rows if not e.get("found")],
            "profile": profile(seg, episodes)}


def _vn(x: float, d: int = 1) -> str:
    return f"{x:.{d}f}".replace(".", ",")


# ------------------------------------------------------------------------------------------------ kế hoạch lấy mẫu
def check_targets(targets: dict[str, float]) -> None:
    bad = [p for p in targets if p not in PHASES]
    if bad:
        raise ValueError(f"khâu không hợp lệ: {', '.join(bad)}")
    for p, s in targets.items():
        if not 0 < float(s) < 1:
            raise ValueError(f"tỉ lệ khâu {PHASE_NAMES[p]} phải trong (0; 1)")
    if sum(float(s) for s in targets.values()) >= 1:
        raise ValueError("tổng tỉ lệ các khâu được tăng phải nhỏ hơn 1")
    if len(targets) >= len(PHASES):
        raise ValueError("phải để ít nhất một khâu không đặt tỉ lệ (giữ trọng số 1)")


def repeat_factors(shares: dict[str, float], targets: dict[str, float]) -> tuple[dict[str, float], list[str]]:
    """k_i = s_i · F / ((1 − S) · f_i), trần `K_CAP`. Trả (k, các khâu bị chặn trần)."""
    check_targets(targets)
    target_sum = sum(float(s) for s in targets.values())
    rest_share = 1.0 - sum(shares[p] for p in targets)
    k, capped = {}, []
    for p, s in targets.items():
        f = shares.get(p) or 0.0
        if f <= 0:
            raise ValueError(f"dataset không có khung nào của khâu {PHASE_NAMES[p]}")
        v = float(s) * rest_share / ((1.0 - target_sum) * f)
        if v > K_CAP:
            capped.append(p)
            v = K_CAP
        k[p] = round(max(v, 1.0) if v >= 1 else v, 4)
    return k, capped


def episode_weights(e: dict[str, Any], k: dict[str, float], lead: dict[str, int]) -> np.ndarray:
    """Trọng số từng khung của một episode: khung của khâu được tăng nhận k của khâu; lead-in (L khung ngay trước khâu,
    kẹp ở đầu episode) nhận cùng k nếu khung đó chưa được tăng. Episode không phân được → toàn 1."""
    w = np.ones(int(e["length"]), dtype=float)
    if not e.get("found"):
        return w
    for p, kp in k.items():
        a, b = e[p]
        w[a:b] = np.maximum(w[a:b], kp)
    for p, kp in k.items():
        a, _ = e[p]
        lo = max(0, a - int(lead.get(p, 0)))
        seg = w[lo:a]
        seg[seg == 1.0] = kp  # chỉ khung chưa tăng (khâu không đặt tỉ lệ)
    return w


def _segments(w: np.ndarray) -> list[list[float]]:
    out, i = [], 0
    while i < len(w):
        j = i
        while j + 1 < len(w) and w[j + 1] == w[i]:
            j += 1
        if w[i] != 1.0:
            out.append([i, j + 1, round(float(w[i]), 4)])
        i = j + 1
    return out


def sampling_plan(seg: dict[str, Any], episodes: list[int] | None, targets: dict[str, float], chunk_size: int,
                  steps: int | None = None, batch_size: int | None = None, seed: int = 0) -> dict[str, Any]:
    """Khối `sampling` của preview + trọng số từng episode cho launcher (data-model "PhaseSamplingConfig")."""
    rows = _select(seg, episodes)
    found = [e for e in rows if e.get("found")]
    if not found:
        raise ValueError("dataset không có episode nào phân được khâu (không thấy lần đóng kẹp)")
    total = sum(e["length"] for e in rows)
    shares = {p: sum(_len(e, p) for e in found) / total for p in PHASES}
    k, capped = repeat_factors(shares, targets)
    lead = {p: int(min(int(chunk_size), round(float(np.median([_len(e, p) for e in found]))))) for p in targets}
    weights = {e["episode_index"]: episode_weights(e, k, lead) for e in rows}
    wsum = sum(float(w.sum()) for w in weights.values())
    after = {p: 0.0 for p in PHASES}
    lead_w = boosted_w = boosted_frames = 0.0
    for e in rows:
        w = weights[e["episode_index"]]
        if e.get("found"):
            for p in PHASES:
                a, b = e[p]
                after[p] += float(w[a:b].sum())
            for p in targets:
                a, _ = e[p]
                lo = max(0, a - lead[p])
                lead_w += float(w[lo:a][w[lo:a] == k[p]].sum())
        boosted = w != 1.0
        boosted_w += float(w[boosted].sum())
        boosted_frames += float(boosted.sum())
    out = {
        "chunk_size": int(chunk_size), "k": k, "capped": capped, "lead_in_frames": lead,
        "shares_before": {p: round(v, 4) for p, v in shares.items()},
        "shares_after": {p: round(v / wsum, 4) for p, v in after.items()},
        "lead_in_share": round(lead_w / wsum, 4), "targets": {p: float(s) for p, s in targets.items()},
        "expanded_frames": round(wsum), "frames": total, "seed": int(seed),
        "batch_size": int(batch_size) if batch_size else None, "warnings": [],
        "episodes": [{"episode_index": e["episode_index"], "weights": _segments(weights[e["episode_index"]]),
                      "length": e["length"],
                      "phases": {p: e[p] for p in PHASES} if e.get("found") else None,
                      "lead_in": ({p: [max(0, e[p][0] - lead[p]), e[p][0]] for p in targets}
                                  if e.get("found") else None)} for e in rows],
    }
    for p in capped:
        out["warnings"].append(f"Khâu {PHASE_NAMES[p]} cần k lớn hơn {K_CAP:g}; đã giới hạn ở {K_CAP:g}, tỉ lệ đạt "
                               f"{_vn(out['shares_after'][p] * 100)}% thay vì {targets[p] * 100:.0f}%")
    for p, s in targets.items():
        if p not in capped and abs(out["shares_after"][p] - float(s)) > 0.02:
            out["warnings"].append(f"Khâu {PHASE_NAMES[p]} thực tế {_vn(out['shares_after'][p] * 100)}% (mục tiêu "
                                   f"{float(s) * 100:.0f}%) vì {lead[p]} khung dẫn trước khâu cũng được tăng")
    if steps and batch_size:
        outside_frames = total - boosted_frames
        outside_share = (wsum - boosted_w) / wsum
        passes = steps * batch_size * outside_share / outside_frames if outside_frames else math.inf
        out["passes_outside_boost"] = round(passes, 2)
        need = math.ceil(MIN_PASSES * outside_frames / (batch_size * outside_share) / 1000) * 1000 if outside_share else None
        out["suggested_steps"] = need if passes < MIN_PASSES else None
        if passes < MIN_PASSES and need:
            out["warnings"].append(f"Phần ngoài khâu được tăng chỉ được xem {_vn(passes)} lượt; tăng steps lên "
                                   f"{need:,} để đạt {MIN_PASSES:g} lượt".replace(",", "."))
    return out


# ------------------------------------------------------------------------------------------------ thời gian khâu (US3)
def _first(xs, pred) -> int | None:
    return next((i for i, x in enumerate(xs) if pred(x)), None)


def trial_phases(t: dict[str, Any], hold_s: float = SQUEEZE_FRAMES / 30.0) -> dict[str, Any]:
    """Thời lượng từng khâu của một trial policy (giây). reach = skill_t0 → đóng kẹp đầu tiên; squeeze = đóng → nhấc
    (hoặc + hold khi không thấy nhấc); extract = hết squeeze → handover_t. Thiếu đầu vào → None. Bản ghi cũ không có
    `skill_t0`: suy ra là mẫu đầu tiên lệnh kẹp vượt 0,01 (policy mở kẹp), nguồn ghi "derived"."""
    tel = t.get("telemetry") or {}
    ts, cmd = tel.get("t"), tel.get("grip_cmd")
    out: dict[str, Any] = {"reach": None, "squeeze": None, "extract": None, "source": "measured"}
    t0 = t.get("skill_t0")
    if t0 is None and ts and cmd:
        i = _first(cmd, lambda c: c > CLOSE_CMD_M)
        t0 = ts[i] if i is not None else None
        out["source"] = "derived"
    if t0 is None or not ts or not cmd:
        return out
    start = _first(ts, lambda x: x >= t0) or 0
    close_i = next((i for i in range(max(start, 1), len(cmd)) if cmd[i - 1] > CLOSE_CMD_M >= cmd[i]), None)
    if close_i is None:
        return out
    close_t = float(ts[close_i])
    out["reach"] = round(close_t - float(t0), 3)
    held, pos = tel.get("held"), tel.get("target_pos")
    lift_t = None
    if held and pos:
        z0 = float(pos[close_i][2])
        j = next((i for i in range(close_i, len(held))
                  if held[i] == t.get("target") and float(pos[i][2]) - z0 >= 0.01), None)
        lift_t = float(ts[j]) if j is not None else None
    s_end = lift_t if lift_t is not None else close_t + hold_s
    out["squeeze"] = round(s_end - close_t, 3)
    h = t.get("handover_t")
    if h is None:
        h = (t.get("handover") or {}).get("t")
    if h is not None and float(h) >= s_end:
        out["extract"] = round(float(h) - s_end, 3)
    return out


def _kn(k: int, n: int) -> dict[str, Any]:
    from src.services.studio_indexer import wilson

    lo, hi = wilson(k, n)
    return {"k": k, "n": n, "rate": (k / n) if n else None, "lo": lo, "hi": hi}


def phase_timing(trials: list[dict[str, Any]], expert_profile: list[dict[str, Any]] | None) -> list[dict[str, Any]]:
    """Mỗi khâu: trung vị của policy, dải p5–p95 của expert (dữ liệu huấn luyện), số trial chậm / nhanh hơn dải (k/n +
    Wilson). Khâu không trial nào đo được → policy None ("chưa đo")."""
    per = [trial_phases(t) for t in trials if t.get("scenario") and t.get("stage") != "refused"]
    band = {r["phase"]: r.get("duration_s") or {} for r in (expert_profile or [])}
    out = []
    for p in PHASES:
        xs = [r[p] for r in per if r[p] is not None]
        b = band.get(p) or {}
        expert = {"p5": b["p5"], "p95": b["p95"]} if "p5" in b else None
        row: dict[str, Any] = {"phase": p, "policy": None, "expert": expert, "above": None, "below": None,
                               "source": None}
        if xs:
            row["policy"] = {"median": round(float(np.median(xs)), 3), "n": len(xs)}
            row["source"] = "derived" if any(r["source"] == "derived" for r in per if r[p] is not None) else "measured"
            if expert:
                row["above"] = _kn(sum(1 for x in xs if x > expert["p95"]), len(xs))
                row["below"] = _kn(sum(1 for x in xs if x < expert["p5"]), len(xs))
        out.append(row)
    return out

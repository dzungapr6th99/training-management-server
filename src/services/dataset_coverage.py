"""Phân tích độ phủ yếu tố môi trường và danh sách đối tượng của dataset LeRobot (từ meta/scope.json & meta/tasks.*)."""

from __future__ import annotations

import itertools
import json
import math
import re
from collections import Counter
from pathlib import Path
from typing import Any

AXES = ("visual", "spatial", "geometry", "physical")
AXIS_LABELS = {
    "visual": "Ánh sáng/Màu",
    "spatial": "Vị trí/Chật",
    "geometry": "Kích thước",
    "physical": "Khối lượng/Ma sát",
}
BUCKET_LABELS = ("Thấp (<35)", "Chuẩn (35–65)", "Cao (>65)")
_OBJ_RE = re.compile(r"pick\s+(?:the\s+)?(.+?)\s+from\s+(?:the\s+bin\s+in\s+)?(.+)$", re.IGNORECASE)


def _bucket(val: float | None) -> str | None:
    if val is None:
        return None
    if val < 35.0:
        return BUCKET_LABELS[0]
    if val <= 65.0:
        return BUCKET_LABELS[1]
    return BUCKET_LABELS[2]


def _read_tasks(meta_dir: Path) -> list[dict[str, Any]]:
    pq_path = meta_dir / "tasks.parquet"
    if pq_path.is_file():
        try:
            import pyarrow.parquet as pq  # type: ignore

            table = pq.read_table(pq_path)
            d = table.to_pydict()
            tasks = d.get("task") or []
            idxs = d.get("task_index") or list(range(len(tasks)))
            return [{"task_index": i, "task": t} for i, t in zip(idxs, tasks) if isinstance(t, str)]
        except Exception:
            pass
    jsonl_path = meta_dir / "tasks.jsonl"
    if jsonl_path.is_file():
        out = []
        for line in jsonl_path.read_text(encoding="utf-8").splitlines():
            try:
                row = json.loads(line)
                if isinstance(row.get("task"), str):
                    out.append(row)
            except ValueError:
                continue
        return out
    return []


def _parse_objects(tasks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_obj: dict[str, dict[str, Any]] = {}
    for row in tasks:
        text = str(row.get("task") or "").strip()
        m = _OBJ_RE.match(text)
        obj_name = m.group(1).strip() if m else text
        bin_name = m.group(2).strip() if m else None
        entry = by_obj.setdefault(obj_name, {"name": obj_name, "task_count": 0, "bins": []})
        entry["task_count"] += 1
        if bin_name and bin_name not in entry["bins"]:
            entry["bins"].append(bin_name)
    return sorted(by_obj.values(), key=lambda x: (-x["task_count"], x["name"]))


def _scope_coverage(scope_path: Path) -> dict[str, Any] | None:
    if not scope_path.is_file():
        return None
    try:
        raw = json.loads(scope_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    per_ep = raw.get("per_episode")
    if not isinstance(per_ep, list) or not per_ep:
        return None

    groups_meta = raw.get("groups") or {}
    active_axes = [
        ax for ax in AXES
        if (groups_meta.get(ax) or {}).get("applied", True)
        and any((ep.get("scope") or {}).get(ax) is not None for ep in per_ep)
    ]
    if not active_axes:
        return None

    combo_counts: Counter[tuple[str, ...]] = Counter()
    pair_counts: Counter[tuple[tuple[str, str], tuple[str, str]]] = Counter()
    diff_counts: Counter[str] = Counter()

    for ep in per_ep:
        sc = ep.get("scope") or {}
        buckets = tuple(_bucket(sc.get(ax)) or BUCKET_LABELS[1] for ax in active_axes)
        combo_counts[buckets] += 1
        for i, j in itertools.combinations(range(len(active_axes)), 2):
            pair_counts[((active_axes[i], buckets[i]), (active_axes[j], buckets[j]))] += 1
        varied = ep.get("varied")
        n_var = len(varied) if isinstance(varied, list) else sum(1 for b in buckets if b != BUCKET_LABELS[1])
        key = "3+ yếu tố" if n_var >= 3 else f"{n_var} yếu tố"
        diff_counts[key] += 1

    total_ep = len(per_ep)
    all_combos = list(itertools.product(*(BUCKET_LABELS for _ in active_axes)))
    full_total = len(all_combos)
    full_covered = sum(1 for c in all_combos if combo_counts.get(c, 0) > 0)

    all_pairs = [
        ((active_axes[i], bi), (active_axes[j], bj))
        for i, j in itertools.combinations(range(len(active_axes)), 2)
        for bi in BUCKET_LABELS
        for bj in BUCKET_LABELS
    ]
    pairwise_total = len(all_pairs)
    pairwise_covered = sum(1 for p in all_pairs if pair_counts.get(p, 0) > 0)

    # Normalized Shannon entropy over active combinations (0..100%)
    if full_total <= 1 or total_ep == 0:
        uniformity_pct = 100.0
    else:
        ent = -sum((cnt / total_ep) * math.log(cnt / total_ep) for cnt in combo_counts.values() if cnt > 0)
        uniformity_pct = round(100.0 * ent / math.log(full_total), 1)

    def _fmt_tags(combo: tuple[str, ...]) -> list[dict[str, str]]:
        return [{"axis": active_axes[i], "label": AXIS_LABELS[active_axes[i]], "bucket": combo[i]} for i in range(len(active_axes))]

    top_combos = [
        {"tags": _fmt_tags(c), "count": cnt, "pct": round(100.0 * cnt / total_ep, 1)}
        for c, cnt in combo_counts.most_common(8)
    ]
    missing_combos = [
        {"tags": _fmt_tags(c), "count": combo_counts.get(c, 0)}
        for c in sorted(all_combos, key=lambda x: (combo_counts.get(x, 0), x))
        if combo_counts.get(c, 0) < 3
    ][:12]

    difficulty = [
        {"label": lbl, "count": diff_counts.get(lbl, 0), "pct": round(100.0 * diff_counts.get(lbl, 0) / total_ep, 1)}
        for lbl in ("0 yếu tố", "1 yếu tố", "2 yếu tố", "3+ yếu tố")
    ]

    return {
        "active_axes": [{"id": ax, "label": AXIS_LABELS[ax]} for ax in active_axes],
        "summary": {
            "total_episodes": total_ep,
            "full_covered": full_covered,
            "full_total": full_total,
            "full_pct": round(100.0 * full_covered / full_total, 1) if full_total else 0.0,
            "pairwise_covered": pairwise_covered,
            "pairwise_total": pairwise_total,
            "pairwise_pct": round(100.0 * pairwise_covered / pairwise_total, 1) if pairwise_total else 0.0,
            "uniformity_pct": uniformity_pct,
        },
        "difficulty": difficulty,
        "top_combinations": top_combos,
        "missing_combinations": missing_combos,
    }


def compute_dataset_coverage(dataset_dir: Path | None) -> dict[str, Any] | None:
    if dataset_dir is None or not dataset_dir.is_dir():
        return None
    meta_dir = dataset_dir / "meta"
    if not meta_dir.is_dir():
        return None
    env = _scope_coverage(meta_dir / "scope.json")
    objects = _parse_objects(_read_tasks(meta_dir))
    if not env and not objects:
        return None
    return {"environment": env, "objects": objects}

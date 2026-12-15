"""Nguồn gốc của một dataset: tác vụ, split (train / validation), dải seed (ADR-015).

Vì sao tồn tại: job sinh dữ liệu biết mình sinh bộ train hay validation, nhưng tên dataset do pipeline đặt luôn là
`dual_orca_pick_<set>_all`, nên sau khi sinh không còn cách nào biết. Job ghi `meta/studio.json` cạnh `meta/info.json` của
LeRobot; chỉ mục đọc file này cho tác vụ, màn Dataset đọc cho split. Dataset không có file (sinh bằng script tay, bản cũ)
→ `None`: màn hiện "không rõ", chỉ mục đoán tác vụ theo tên như trước.

Bộ test (seed 100 000+, hoặc `STUDIO_TEST_SEED_BASE` của lab) không bao giờ là dataset, nên không có split "test" ở đây.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

ORIGIN_FILE = Path("meta") / "studio.json"
# Dải seed của từng split khi sinh dữ liệu (form sinh dữ liệu, `flow_jobs.SEED_BASE`). Validation: bố cục không có ở bộ nào
# khác, để chọn checkpoint.
SPLIT_SEEDS: dict[str, tuple[int, int]] = {"train": (0, 39_999), "validation": (50_000, 99_999)}
SPLITS = tuple(SPLIT_SEEDS)


def write_origin(dataset_dir: Path, *, task_id: str, split: str, randomize: bool = False,
                 job_id: int | None = None, source: str = "generate", seeds_known: bool = True,
                 synthetic: bool | None = None) -> Path:
    """Ghi `meta/studio.json` vào dataset LeRobot. Ghi đè bản cũ của cùng dataset (job chạy lại).

    `source`: "generate" (job sinh dữ liệu, biết dải seed), "combine" (gộp các bộ cùng split) hoặc "upload" (người
    dùng tải lên: dải seed không kiểm được, `seeds_known=False`). `synthetic`: người tải lên xác nhận dữ liệu tổng hợp, không có người (đề bài: không PII)."""
    if split not in SPLIT_SEEDS:
        raise ValueError(f"split phải là một trong {SPLITS}, nhận '{split}'")
    first, last = SPLIT_SEEDS[split] if seeds_known else (None, None)
    path = dataset_dir / ORIGIN_FILE
    path.parent.mkdir(parents=True, exist_ok=True)
    data = {"task_id": task_id, "split": split, "seed_first": first, "seed_last": last, "randomize": bool(randomize),
            "source": source, "job_id": job_id}
    if synthetic is not None:
        data["synthetic"] = bool(synthetic)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    return path


def read_origin(dataset_dir: Path) -> dict[str, Any] | None:
    """Đọc `meta/studio.json`; thiếu file hoặc file sai định dạng → None (không đoán bừa split)."""
    try:
        data = json.loads((dataset_dir / ORIGIN_FILE).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict) or data.get("split") not in SPLIT_SEEDS:
        return None
    out: dict[str, Any] = {"split": data["split"]}
    if isinstance(data.get("task_id"), str) and data["task_id"]:
        out["task_id"] = data["task_id"]
    for k in ("seed_first", "seed_last"):  # tải lên: không có dải seed kiểm được → None, không đoán theo split
        v = data.get(k)
        out[k] = v if isinstance(v, int) and not isinstance(v, bool) else None
    out["randomize"] = bool(data.get("randomize"))
    out["source"] = data["source"] if data.get("source") in ("generate", "upload", "combine", "hf") else "generate"
    return out

"""Ghi stats từng episode (`stats/<feature>/<stat>` trong meta/episodes) vào một dataset tạm của test, như LeRobot v3
ghi khi tạo dataset (`save_episode`). Dataset mẫu viết tay (`tests/studio_sample.py`) không đi qua LeRobot nên không
có các cột này; test cần stats chuẩn hóa theo episode train gọi hàm này trên bản tạm của nó."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

FEATURES = ("observation.state", "action")


def add_episode_stats(dataset_dir: Path) -> None:
    """Tính min / max / mean / std / count từng episode từ data/*.parquet rồi ghi vào meta/episodes/*.parquet."""
    frames: dict[int, dict[str, list]] = {}
    for f in sorted((dataset_dir / "data").rglob("*.parquet")):
        t = pq.read_table(f).to_pydict()
        for i, e in enumerate(t["episode_index"]):
            for feature in FEATURES:
                frames.setdefault(int(e), {}).setdefault(feature, []).append(t[feature][i])
    for f in sorted((dataset_dir / "meta" / "episodes").rglob("*.parquet")):
        t = pq.read_table(f)
        cols = {n: t.column(n).to_pylist() for n in t.column_names}
        for e in cols["episode_index"]:
            for feature, rows in frames[int(e)].items():
                x = np.asarray(rows, dtype=np.float64)
                for stat, v in (("min", x.min(0)), ("max", x.max(0)), ("mean", x.mean(0)), ("std", x.std(0)),
                                ("count", np.array([len(x)]))):
                    cols.setdefault(f"stats/{feature}/{stat}", []).append(v.tolist())
        pq.write_table(pa.table(cols), f)

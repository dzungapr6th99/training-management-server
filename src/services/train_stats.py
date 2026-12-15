"""Stats chuẩn hóa chỉ từ các episode train (không rò rỉ từ episode validation / ngoài bộ lọc DR).

lerobot đọc `<dataset.root>/meta/stats.json` (mọi episode của dataset) kể cả khi `--dataset.episodes` chỉ giữ một phần,
nên normalizer của run giữ lại validation hay train trên một phần lọc theo DR đã "thấy" các episode ngoài phần train.

Cách sửa: đổi đầu vào, không vá lerobot. Mỗi run train trên một phần episode có một dataset root riêng
(`<data_root>/cache/train_roots/<run>/`, không trong `outputs/` vì chỉ mục coi mọi thư mục ở đó là run): `meta/` là bản sao của dataset gốc với `stats.json` tính lại từ các episode train, còn
`data/`, `videos/`... là link tới dataset gốc (không chép dữ liệu). Job truyền `--dataset.root` là thư mục này, các cờ
khác (kể cả `--dataset.episodes`) như cũ, nên lerobot, `phase_train.py`, TurboVLA đều dùng đúng stats mà không đổi gì.

Vòng đời: thư mục run là tạm (dựng khi job bắt đầu, xóa khi job kết thúc); stats của run nằm lâu dài trong checkpoint
(normalizer lerobot lưu cùng model) và trong `outputs/<run>.train_stats.json` (bản ghi nhỏ để đối chiếu).

Gộp stats như lerobot 0.6.1 `aggregate_feature_stats`, từ cột `stats/<feature>/<stat>` của `meta/episodes/*.parquet`:
min / max theo phần tử, mean theo trọng số count, std theo công thức phương sai song song, quantile (q01, q10...) là
trung bình có trọng số count của quantile từng episode. Chọn mọi episode thì ra đúng `stats.json` của lerobot.
"""

from __future__ import annotations

import json
import os
import shutil
import stat
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import numpy as np

STATS_PREFIX = "stats/"
MARKER = ".train_root.json"  # chỉ thư mục có file này mới được `remove_train_root` xóa


# ------------------------------------------------------------------------------------------------ gộp stats
def episode_stats(root: Path | str, episodes: Iterable[int]) -> dict[int, dict[str, dict[str, np.ndarray]]]:
    """Stats từng episode của `episodes`, đọc từ `meta/episodes/*.parquet`: {episode: {feature: {stat: array}}}.

    ValueError khi dataset không có stats từng episode hoặc thiếu episode."""
    import pyarrow.parquet as pq

    want = {int(e) for e in episodes}
    files = sorted((Path(root) / "meta" / "episodes").rglob("*.parquet"))
    if not files:
        raise ValueError(f"{root}: no meta/episodes/*.parquet (per-episode stats)")
    out: dict[int, dict[str, dict[str, np.ndarray]]] = {}
    for f in files:
        names = [n for n in pq.read_schema(f).names if n == "episode_index" or n.startswith(STATS_PREFIX)]
        if len(names) == 1:
            raise ValueError(f"{f}: no stats/ columns")
        table = pq.read_table(f, columns=names)
        index = table.column("episode_index").to_pylist()
        rows = [i for i, e in enumerate(index) if int(e) in want]
        if not rows:
            continue
        cols = {n: table.column(n).to_pylist() for n in names if n != "episode_index"}
        for i in rows:
            ep: dict[str, dict[str, np.ndarray]] = {}
            for n, values in cols.items():
                feature, stat = n[len(STATS_PREFIX):].rsplit("/", 1)
                if values[i] is not None:
                    ep.setdefault(feature, {})[stat] = np.atleast_1d(np.asarray(values[i], dtype=np.float64))
            out[int(index[i])] = ep
    missing = sorted(want - out.keys())
    if missing:
        raise ValueError(f"{root}: no per-episode stats for episodes {missing[:10]}")
    return out


def aggregate(stats_list: list[dict[str, np.ndarray]]) -> dict[str, np.ndarray]:
    """Stats của một feature trên nhiều episode (lerobot 0.6.1 `aggregate_feature_stats`)."""
    if not stats_list:
        raise ValueError("no stats to aggregate")
    means = np.stack([s["mean"] for s in stats_list])
    variances = np.stack([s["std"] ** 2 for s in stats_list])
    counts = np.stack([s["count"] for s in stats_list])
    total = counts.sum(axis=0)
    while counts.ndim < means.ndim:
        counts = np.expand_dims(counts, axis=-1)
    mean = (means * counts).sum(axis=0) / total
    variance = ((variances + (means - mean) ** 2) * counts).sum(axis=0) / total
    out = {
        "min": np.min(np.stack([s["min"] for s in stats_list]), axis=0),
        "max": np.max(np.stack([s["max"] for s in stats_list]), axis=0),
        "mean": mean,
        "std": np.sqrt(variance),
        "count": total,
    }
    for q in (k for k in stats_list[0] if k.startswith("q") and k[1:].isdigit()):
        if all(q in s for s in stats_list):
            out[q] = (np.stack([s[q] for s in stats_list]) * counts).sum(axis=0) / total
    return out


def train_stats(root: Path | str, episodes: Iterable[int]) -> dict[str, dict[str, np.ndarray]]:
    """Stats chuẩn hóa chỉ trên `episodes`: {feature: {stat: array}}, cùng dạng `meta.stats` của lerobot."""
    per_ep = episode_stats(root, episodes)
    features = {f for ep in per_ep.values() for f in ep}
    return {f: aggregate([ep[f] for ep in per_ep.values() if f in ep]) for f in sorted(features)}


def stats_json(root: Path | str, episodes: Iterable[int]) -> dict[str, dict[str, Any]]:
    """Nội dung `stats.json` cho các episode train: bản gốc của dataset, mọi feature có stats từng episode được tính lại
    (feature chỉ có trong bản gốc giữ nguyên). Giá trị là list như lerobot ghi."""
    original = Path(root) / "meta" / "stats.json"
    out: dict[str, dict[str, Any]] = json.loads(original.read_text(encoding="utf-8")) if original.is_file() else {}
    for feature, stats in train_stats(root, episodes).items():
        out[feature] = {k: np.asarray(v).tolist() for k, v in stats.items()}
    return out


# ------------------------------------------------------------------------------------------------ dataset root của run
def _link(src: Path, dst: Path) -> None:
    """Link `dst` → `src` không chép dữ liệu: thư mục = symlink, trên Windows không có quyền thì junction; file =
    hardlink, khác ổ thì chép."""
    if src.is_dir():
        try:
            os.symlink(src, dst, target_is_directory=True)
        except OSError:
            if os.name != "nt":
                raise
            import _winapi

            _winapi.CreateJunction(str(src), str(dst))
    else:
        try:
            os.link(src, dst)
        except OSError:
            shutil.copy2(src, dst)


def prepare_train_root(dataset_root: Path | str, episodes: Iterable[int], dest: Path | str,
                       stats: dict[str, dict[str, Any]] | None = None, inputs: list[str] | None = None) -> Path:
    """Dựng dataset root của run ở `dest`: `meta/` chép từ dataset gốc với `stats.json` = `stats` (mặc định tính từ
    `episodes`), mọi mục khác ở gốc dataset là link. Dựng lại từ đầu nếu `dest` đã có (job chạy lại)."""
    src, dest = Path(dataset_root).resolve(), Path(dest)
    episodes = sorted({int(e) for e in episodes})
    if not (src / "meta" / "info.json").is_file():
        raise ValueError(f"{src}: không phải dataset LeRobot (thiếu meta/info.json)")
    if dest.resolve() == src or src in dest.resolve().parents:
        raise ValueError("thư mục của run không được nằm trong dataset gốc")
    stats = stats if stats is not None else stats_json(src, episodes)
    remove_train_root(dest)
    dest.mkdir(parents=True)
    (dest / MARKER).write_text(json.dumps({"dataset_root": str(src), "episodes": len(episodes)}), encoding="utf-8")
    shutil.copytree(src / "meta", dest / "meta", ignore=shutil.ignore_patterns("stats.json"))
    vectors = []
    discarded = set()
    if inputs:
        from src.services.training_inputs import STATE, filter_features

        info_path = dest / "meta/info.json"
        info = json.loads(info_path.read_text(encoding="utf-8"))
        original_keys = set(info["features"])
        filter_features(info, inputs)
        discarded = original_keys - info["features"].keys()
        vectors = [key for key in inputs if info["features"][key]["dtype"] in {"float32", "float64"}]
        if vectors:
            # LeRobot ACT consumes state through observation.state, so fuse only the requested vectors.
            keys = [STATE, *vectors]
            parts = [stats[key] for key in keys]
            shared = set(parts[0]).intersection(*(part.keys() for part in parts[1:])) - {"count"}
            state_stats = {name: [value for part in parts for value in part[name]] for name in sorted(shared)}
            if "count" in parts[0]:
                state_stats["count"] = parts[0]["count"]
            stats = {**stats, STATE: state_stats}
            state = info["features"][STATE]
            state["names"] = (state.get("names") or [f"joint_{i}" for i in range(state["shape"][0])]) + [
                f"{key}.{i}" for key in vectors for i in range(info["features"][key]["shape"][0])
            ]
            state["shape"] = [len(state["names"])]
            for key in vectors:
                del info["features"][key]
        info_path.write_text(json.dumps(info, indent=2), encoding="utf-8")
        stats = {key: stat for key, stat in stats.items() if key in info["features"]}
    (dest / "meta" / "stats.json").write_text(json.dumps(stats, indent=1), encoding="utf-8")
    for item in src.iterdir():
        if item.name == "meta":
            continue
        if item.name == "data" and (vectors or discarded):
            import pyarrow as pa
            import pyarrow.parquet as pq

            files = list(item.rglob("*.parquet"))
            dropped = {source: discarded.intersection(pq.read_schema(source).names) for source in files}
            if vectors or any(dropped.values()):
                (dest / MARKER).write_text(json.dumps({
                    "dataset_root": str(src), "episodes": len(episodes), "owned_data": True,
                }), encoding="utf-8")
                for source in files:
                    target = dest / source.relative_to(src)
                    target.parent.mkdir(parents=True, exist_ok=True)
                    table = pq.read_table(source).drop(sorted(dropped[source]))
                    if vectors:
                        values = np.concatenate([np.asarray(table[key].to_pylist(), dtype=np.float32)
                                                 for key in [STATE, *vectors]], axis=1)
                        state_values = pa.FixedSizeListArray.from_arrays(pa.array(values.ravel()), values.shape[1])
                        table = table.set_column(table.schema.get_field_index(STATE), STATE, state_values).drop(vectors)
                    # Hugging Face casts against info.json and also checks its embedded parquet schema.
                    pq.write_table(table.replace_schema_metadata(None), target)
                continue
        _link(item, dest / item.name)
    return dest


def remove_train_root(dest: Path | str) -> bool:
    """Xóa dataset root của run. Chỉ gỡ link (không đi vào trong, dataset gốc không bị đụng), xóa bản chép `meta/`.
    Không có file đánh dấu thì không xóa gì (False), để không bao giờ xóa nhầm thư mục khác."""
    dest = Path(dest)
    if not (dest / MARKER).is_file():
        return False
    marker = json.loads((dest / MARKER).read_text(encoding="utf-8"))
    for item in dest.iterdir():
        owned = item.name == "meta" or (item.name == "data" and marker.get("owned_data"))
        reparse = getattr(item.lstat(), "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
        if owned and not item.is_symlink() and not reparse:
            shutil.rmtree(item)
        elif item.is_file() and not item.is_symlink():
            item.unlink()  # hardlink / bản chép: chỉ mất tên này, file gốc còn
        else:  # symlink thư mục / junction: gỡ link; thư mục thật còn nội dung thì báo lỗi, không xóa
            try:
                item.unlink()
            except OSError:
                os.rmdir(item)
    dest.rmdir()
    return True


def record_path(outputs: Path | str, run: str) -> Path:
    """`outputs/<run>.train_stats.json`: cạnh thư mục run, không ở trong (lerobot từ chối output_dir đã có)."""
    return Path(outputs) / f"{run}.train_stats.json"


def write_record(path: Path | str, dataset_id: str, episodes: Iterable[int], stats: dict[str, dict[str, Any]]) -> None:
    """Bản ghi lâu dài của run (`outputs/<run>.train_stats.json`): stats chuẩn hóa đã dùng, để đối chiếu với checkpoint."""
    episodes = sorted({int(e) for e in episodes})
    Path(path).write_text(json.dumps({"dataset": dataset_id, "episodes": episodes, "stats": stats}), encoding="utf-8")


def read_record(outputs: Path | str, run: str | None, dataset_id: str) -> dict[str, Any] | None:
    """Bản ghi stats của `run` nếu có và đúng `dataset_id`; None khi run train trên cả dataset (không có bản ghi), bản ghi
    hỏng, hoặc model đã được gắn dataset khác (lúc đó so với dataset được khai mới bắt được khai sai)."""
    if not run or any(b in run for b in ("/", "\\", "..")):
        return None
    try:
        record = json.loads(record_path(outputs, run).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    ok = isinstance(record, dict) and record.get("dataset") == dataset_id and isinstance(record.get("stats"), dict)
    return record if ok else None

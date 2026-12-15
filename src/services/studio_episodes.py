"""Episode của dataset LeRobot v3 (ADR-012, spec 001 US1) — hiện thực `EpisodeReader`.

Chép từ `apps/Training-Management-Server/backend/app/episodes.py` (bản cũ giữ nguyên): danh sách episode
(meta/episodes), đoạn video từng camera (videos/<key>/chunk-X/file-Y.mp4 + mốc thời gian), chuỗi state/action
(data/chunk-X/file-Y.parquet). Chỉ đọc.

Khác bản cũ (không đổi kết quả trả về): cache theo instance thay vì biến toàn cục; đường dẫn dataset / video phải
nằm trong mốc gốc dữ liệu đã cấu hình (spec FR-011).
"""

from __future__ import annotations

import re
import threading
from pathlib import Path
from typing import Any

import pyarrow.compute as pc
import pyarrow.parquet as pq

from src.models.training import EpisodeDetail, EpisodeList, EpisodeSeries
from src.services.studio_db import StudioPaths, jload, one, unusable_db_as_unavailable

CAM_RE = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9_.-]*$")


class StudioEpisodes:
    def __init__(self, paths: StudioPaths):
        self.paths = paths
        self._lock = threading.Lock()
        self._cache: dict[str, tuple[tuple, list[dict[str, Any]]]] = {}

    # ---------------------------------------------------------------- helpers
    @staticmethod
    def _video_features(ds: dict) -> dict[str, str]:
        from src.services.training_inputs import IMAGE_PREFIX

        features = jload(ds.get("features"), None)
        if features is None:
            return {name: IMAGE_PREFIX + name for name in jload(ds["cameras"], [])}
        return {feature["key"].removeprefix(IMAGE_PREFIX): feature["key"]
                for feature in features if feature["kind"] == "video"}

    def _dataset_row(self, ds_id: str) -> dict | None:
        con = self.paths.connect_ro()
        try:
            with unusable_db_as_unavailable(self.paths.require_db()):
                return one(con, "SELECT * FROM dataset WHERE id=?", (ds_id,))
        finally:
            con.close()

    def _inside_root(self, p: Path) -> bool:
        try:
            p.resolve().relative_to(self.paths.require_root().resolve())
        except ValueError:
            return False
        return True

    def _root(self, ds: dict) -> Path | None:
        """Thư mục dataset (tương đối mốc gốc dữ liệu); nằm ngoài mốc gốc → None (FR-011)."""
        p = self.paths.require_root() / ds["path"]
        return p if self._inside_root(p) else None

    def _load_meta(self, ds_id: str) -> list[dict[str, Any]] | None:
        """Episode table of a dataset as a list of dicts (cached until meta/episodes changes)."""
        ds = self._dataset_row(ds_id)
        if not ds:
            return None
        root = self._root(ds)
        if root is None:
            return None
        files = sorted((root / "meta" / "episodes").rglob("*.parquet"))
        sig = tuple((str(f), f.stat().st_mtime_ns) for f in files)
        with self._lock:
            hit = self._cache.get(ds_id)
            if hit and hit[0] == sig:
                return hit[1]
        cams = self._video_features(ds)
        cols = [
            "episode_index",
            "tasks",
            "length",
            "dataset_from_index",
            "dataset_to_index",
            "data/chunk_index",
            "data/file_index",
        ]
        for key in cams.values():
            k = f"videos/{key}/"
            cols += [k + "chunk_index", k + "file_index", k + "from_timestamp", k + "to_timestamp"]
        found = []
        for f in files:
            have = set(pq.ParquetFile(f).schema_arrow.names)
            found += pq.read_table(f, columns=[c for c in cols if c in have]).to_pylist()
        found.sort(key=lambda r: r["episode_index"])
        out = []
        for r in found:
            t = r.get("tasks")
            out.append(
                {
                    "episode": r["episode_index"],
                    "task": (t[0] if isinstance(t, list) and t else t),
                    "length": r["length"],
                    "from_index": r["dataset_from_index"],
                    "to_index": r["dataset_to_index"],
                    "data_chunk": r["data/chunk_index"],
                    "data_file": r["data/file_index"],
                    "videos": {
                        c: {
                            "chunk": r[f"videos/{cams[c]}/chunk_index"],
                            "file": r[f"videos/{cams[c]}/file_index"],
                            "from": r[f"videos/{cams[c]}/from_timestamp"],
                            "to": r[f"videos/{cams[c]}/to_timestamp"],
                        }
                        for c in cams
                        if f"videos/{cams[c]}/chunk_index" in r
                    },
                }
            )
        with self._lock:
            self._cache[ds_id] = (sig, out)
        return out

    # ---------------------------------------------------------------- use case
    def list_episodes(self, dataset_id: str, offset: int = 0, limit: int = 50, q: str | None = None) -> EpisodeList | None:
        meta = self._load_meta(dataset_id)
        if meta is None:
            return None
        found = meta
        if q:
            ql = q.lower()
            found = [r for r in meta if ql in (r["task"] or "").lower() or ql == str(r["episode"])]
        fps = (self._dataset_row(dataset_id) or {}).get("fps") or 25
        page = [
            {"episode": r["episode"], "task": r["task"], "length": r["length"], "seconds": round(r["length"] / fps, 1)}
            for r in found[offset : offset + limit]
        ]
        return EpisodeList.model_validate({"total": len(found), "offset": offset, "episodes": page})

    def episode_detail(self, dataset_id: str, episode: int) -> EpisodeDetail | None:
        meta = self._load_meta(dataset_id)
        if meta is None:
            return None
        ds = self._dataset_row(dataset_id)
        if not 0 <= episode < len(meta) or meta[episode]["episode"] != episode:
            return None  # bản cũ trả {"error": ...} rồi route đổi thành 404
        r = meta[episode]
        root = self._root(ds)
        data_file = root / "data" / f"chunk-{r['data_chunk']:03d}" / f"file-{r['data_file']:03d}.parquet"
        return EpisodeDetail.model_validate(
            {
                "dataset": dataset_id,
                "episode": episode,
                "task": r["task"],
                "length": r["length"],
                "fps": ds["fps"],
                "seconds": round(r["length"] / ds["fps"], 2),
                "videos": {
                    c: {
                        **v,
                        "url": f"/api/media/{dataset_id}/{c}/{v['chunk']}/{v['file']}",
                        "available": self.video_path(dataset_id, c, v["chunk"], v["file"]) is not None,
                    }
                    for c, v in r["videos"].items()
                },
                "has_data": data_file.is_file(),
                "feature_names": jload(ds["feature_names"], {}),
            }
        )

    def series(self, dataset_id: str, episode: int) -> EpisodeSeries | None:
        """state/action of one episode. LeRobot writes one parquet row group per episode, so read that group directly
        and fall back to a filtered read when the layout differs."""
        meta = self._load_meta(dataset_id)
        ds = self._dataset_row(dataset_id)
        if meta is None or not 0 <= episode < len(meta):
            return None
        r = meta[episode]
        f = self._root(ds) / "data" / f"chunk-{r['data_chunk']:03d}" / f"file-{r['data_file']:03d}.parquet"
        if not f.is_file():
            return None  # metadata-only copy of the dataset (no data/ folder on this machine)
        pf = pq.ParquetFile(f)
        cols = ["observation.state", "action", "frame_index", "episode_index"]
        t = None
        first_ep = min(m["episode"] for m in meta if (m["data_chunk"], m["data_file"]) == (r["data_chunk"], r["data_file"]))
        g = episode - first_ep
        if 0 <= g < pf.num_row_groups:
            cand = pf.read_row_group(g, columns=cols)
            if len(cand) and set(cand["episode_index"].to_pylist()) == {episode}:
                t = cand
        if t is None:
            full = pq.read_table(f, columns=cols)
            t = full.filter(pc.equal(full["episode_index"], episode))
        return EpisodeSeries.model_validate(
            {
                "frames": t["frame_index"].to_pylist(),
                "state": t["observation.state"].to_pylist(),
                "action": t["action"].to_pylist(),
            }
        )

    def video_path(self, dataset_id: str, camera: str, chunk: int, file: int) -> Path | None:
        ds = self._dataset_row(dataset_id)
        key = self._video_features(ds).get(camera) if ds else None
        if not key or not CAM_RE.fullmatch(camera):
            return None
        root = self._root(ds)
        if root is None:
            return None
        p = root / "videos" / key / f"chunk-{chunk:03d}" / f"file-{file:03d}.mp4"
        return p if p.is_file() and self._inside_root(p) else None

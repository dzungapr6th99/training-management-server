"""Tải dataset LeRobot v3 lên server (ADR-015): zip thư mục dataset → kiểm → `datasets/lerobot/<id>`.

1. Chỉ nhận zip. Giữ file thuộc dataset LeRobot (`meta/*.json`, parquet, mp4, README); file khác bị bỏ qua và báo lại.
   Không giải nén ra ngoài thư mục đích (`..`, đường dẫn tuyệt đối, symlink), giới hạn số file và dung lượng giải nén.
   Zip có một thư mục gốc chứa `meta/info.json` thì bỏ lớp thư mục đó.
2. Phải có `meta/info.json` (LeRobot v3: `codebase_version` v3.x, đặc trưng `observation.state` và `action`),
   `meta/stats.json`, và ít nhất một file parquet trong `data/`. Thống kê chuẩn hóa chạy cùng luật kiểm tra dữ liệu với
   màn Dataset và kiểm tra tĩnh (`check_dataset`): `fail` thì từ chối kèm lý do, `warn` thì nhận kèm cảnh báo.
3. Người tải lên chọn tác vụ (có sẵn hoặc đã thêm từ web) và split (train / validation), và phải xác nhận dữ liệu tổng hợp,
   không có người (đề bài: chỉ dữ liệu tổng hợp không PII). Ghi vào `meta/studio.json` với `source: upload`; dải seed để
   trống vì không kiểm được.
4. Giải nén vào thư mục tạm cạnh `datasets/lerobot`, kiểm xong mới đổi tên thành `datasets/lerobot/<id>`, rồi lập chỉ mục.
"""

from __future__ import annotations

import json
import os
import shutil
import stat
import tempfile
import zipfile
from pathlib import Path, PurePosixPath
from typing import Any

from src.models.training import DatasetUploadResult, StudioConflictError, StudioInvalidError
from src.services.data_check import NORM_FIELDS, check_dataset, norm_entry_problems
from src.services.dataset_origin import SPLITS, write_origin

KEEP = {".json", ".jsonl", ".parquet", ".mp4", ".md"}
MAX_FILES = 20_000
ID_MAX = 80


def _valid_id(dataset_id: str) -> bool:
    return (3 <= len(dataset_id) <= ID_MAX and dataset_id[0].isalnum() and dataset_id.isascii()
            and all(c.isalnum() or c in "_-." for c in dataset_id) and ".." not in dataset_id)


class DatasetUploadService:
    def __init__(self, paths, index, tasks, *, max_bytes: int = 4 << 30):
        """`index`: lập chỉ mục lại sau khi nhận. `tasks`: `TaskStore` (biết id tác vụ hợp lệ)."""
        self.paths, self.index, self.tasks = paths, index, tasks
        self.max_bytes = max_bytes

    def _incoming(self) -> Path:
        d = self.paths.datasets.parent / ".incoming"
        d.mkdir(parents=True, exist_ok=True)
        return d

    def incoming_path(self) -> str:
        fd, name = tempfile.mkstemp(prefix="dataset-", suffix=".upload", dir=self._incoming())
        os.close(fd)
        return name

    # ------------------------------------------------------------------------------------------ giải nén
    def _unpack(self, src: Path, dest: Path) -> tuple[list[str], list[str]]:
        if not zipfile.is_zipfile(src):
            raise StudioInvalidError("tải lên file .zip chứa thư mục dataset LeRobot (meta/, data/, videos/)")
        kept, skipped = [], []
        with zipfile.ZipFile(src) as z:
            infos = [i for i in z.infolist() if not i.is_dir()]
            if len(infos) > MAX_FILES:
                raise StudioInvalidError(f"zip có {len(infos)} file, tối đa {MAX_FILES}")
            if sum(i.file_size for i in infos) > self.max_bytes:
                raise StudioInvalidError("dataset giải nén vượt giới hạn dung lượng")
            names = []
            for info in infos:
                name = PurePosixPath(info.filename.replace("\\", "/"))
                if not name.parts or any(p in ("..", "") or ":" in p for p in name.parts) or name.is_absolute():
                    raise StudioInvalidError(f"zip có đường dẫn không hợp lệ: {info.filename}")
                if stat.S_ISLNK(info.external_attr >> 16):
                    raise StudioInvalidError(f"zip có symlink, không nhận: {info.filename}")
                names.append(name)
            # Một thư mục gốc chứa meta/info.json (zip cả thư mục dataset) → bỏ lớp đó.
            tops = {n.parts[0] for n in names if len(n.parts) > 1}
            strip = (len(tops) == 1 and all(len(n.parts) > 1 for n in names)
                     and PurePosixPath(next(iter(tops)), "meta", "info.json") in names)
            for info, name in zip(infos, names, strict=True):
                rel = PurePosixPath(*name.parts[1:]) if strip else name
                if "__MACOSX" in rel.parts or rel.name.startswith("._") or rel.name == ".DS_Store":
                    continue
                if rel.suffix.lower() not in KEEP:
                    skipped.append(str(rel))
                    continue
                out = dest.joinpath(*rel.parts)
                out.parent.mkdir(parents=True, exist_ok=True)
                with z.open(info) as r, out.open("wb") as w:
                    shutil.copyfileobj(r, w, 1 << 20)
                kept.append(str(rel))
        return kept, skipped

    @staticmethod
    def _read_json(path: Path, what: str) -> Any:
        if not path.is_file():
            raise StudioInvalidError(f"thiếu {what}: không phải dataset LeRobot (zip thư mục chứa meta/, data/)")
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except ValueError as exc:
            raise StudioInvalidError(f"{what} không phải JSON hợp lệ: {exc}") from exc

    # ------------------------------------------------------------------------------------------ chính
    def upload(self, src_path: str, *, dataset_id: str, task_id: str, split: str,
               synthetic: bool) -> DatasetUploadResult:
        src = Path(src_path)
        stage = None
        try:
            if not _valid_id(dataset_id):
                raise StudioInvalidError(f"id gồm chữ, số, _, - hoặc . (3–{ID_MAX} ký tự, bắt đầu bằng chữ / số)")
            if split not in SPLITS:
                raise StudioInvalidError(f"split phải là {' hoặc '.join(SPLITS)}")
            if not synthetic:
                raise StudioInvalidError("chỉ nhận dữ liệu tổng hợp (sinh trong sim), không có người trong hình: "
                                         "xác nhận điều này trước khi tải lên")
            if task_id not in self.tasks.known_ids():
                raise StudioInvalidError(f"tác vụ '{task_id}' không có: chọn tác vụ có sẵn hoặc thêm ở màn Tác vụ")
            target = self.paths.datasets / dataset_id
            if target.exists():
                raise StudioConflictError(f"dataset '{dataset_id}' đã có: chọn id khác (app không ghi đè dữ liệu cũ)")
            stage = Path(tempfile.mkdtemp(prefix="stage-", dir=self._incoming()))
            kept, skipped = self._unpack(src, stage)

            info = self._read_json(stage / "meta" / "info.json", "meta/info.json")
            version = str(info.get("codebase_version", "")) if isinstance(info, dict) else ""
            if not version.startswith("v3"):
                raise StudioInvalidError(f"cần dataset LeRobot v3 (codebase_version v3.x), gói có '{version or '?'}': "
                                         "chuyển bằng script convert của LeRobot rồi tải lại")
            feats = info.get("features") if isinstance(info.get("features"), dict) else {}
            lacking = [k for k in ("observation.state", "action") if k not in feats]
            if lacking:
                raise StudioInvalidError(f"meta/info.json thiếu đặc trưng {', '.join(lacking)}")
            if not any(k.startswith("data/") and k.endswith(".parquet") for k in kept):
                raise StudioInvalidError("không có file parquet nào trong data/")
            stats = self._read_json(stage / "meta" / "stats.json", "meta/stats.json")
            data_check = check_dataset(dataset_id, stats)
            if data_check.status == "fail":
                raise StudioInvalidError(f"kiểm tra dữ liệu không đạt: {data_check.reason}. {data_check.next_step or ''}")
            from src.services.training_inputs import describe_features

            source_path = stage / "meta/sources.json"
            sources = self._read_json(source_path, "meta/sources.json") if source_path.is_file() else None
            if source_path.is_file() and not isinstance(sources, dict):
                raise StudioInvalidError("meta/sources.json phải là một object")
            try:
                features, _ = describe_features(feats, sources)
            except ValueError as exc:
                raise StudioInvalidError(str(exc)) from exc
            for feature in features:
                key = feature["key"]
                if feature["kind"] == "video":
                    if not any(path.startswith(f"videos/{key}/") and path.endswith(".mp4") for path in kept):
                        raise StudioInvalidError(f"Thiếu video trong videos/{key}/")
                else:
                    vector_stats = stats.get(key) or {}
                    if norm_entry_problems(key, vector_stats) or any(
                        len(vector_stats.get(name, [])) != feature["shape"][0] for name in NORM_FIELDS
                    ):
                        raise StudioInvalidError(f"meta/stats.json: thiếu hoặc sai shape mean/std/min/max của {key}")
            warnings = []
            if data_check.status == "warn":
                warnings.append(f"Kiểm tra dữ liệu cảnh báo: {data_check.reason}")
            if not any(k.startswith("videos/") for k in kept) and any(k.startswith("observation.images.") for k in feats):
                warnings.append("info.json khai camera nhưng gói không có video: xem episode / huấn luyện sẽ thiếu ảnh.")
            write_origin(stage, task_id=task_id, split=split, source="upload", seeds_known=False, synthetic=True)
            target.parent.mkdir(parents=True, exist_ok=True)
            stage.rename(target)
            stage = None
            self.index.reindex()
            return DatasetUploadResult(
                id=dataset_id, task_id=task_id, split=split,  # type: ignore[arg-type]
                episodes=info.get("total_episodes"), frames=info.get("total_frames"), files=len(kept),
                skipped=skipped[:200], data_check=data_check, warnings=warnings)
        finally:
            if stage is not None:
                shutil.rmtree(stage, ignore_errors=True)
            src.unlink(missing_ok=True)

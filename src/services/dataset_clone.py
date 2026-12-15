"""Clone dataset để sửa câu prompt mà không chép dữ liệu.

Bộ gốc (base) là dataset LeRobot v3 đầy đủ: `data/` (motion: state, action, task_index từng frame), `videos/` (camera RGB,
depth, ...) và `meta/`. Bộ gốc không bị sửa.

Bản clone `datasets/lerobot/<id>/` chỉ có `meta/` của riêng nó (câu prompt ở `meta/tasks.parquet` và cột `tasks` của
`meta/episodes/`, cùng info / stats / studio.json chép từ nguồn) và `meta/clone.json` ghi bộ gốc. Mọi mục khác (`data/`,
`videos/`, ...) là link tới bộ gốc: symlink tương đối `../<base>/<mục>` (đúng cả ở máy chủ lẫn trong container), Windows
không có quyền symlink thì junction. Vì vậy mọi chỗ đọc dataset (train, validation, xem episode, chuẩn bị GR00T) đọc bản
clone như một dataset thường.

Sửa prompt giữ nguyên `task_index` (nó nằm trong `data/` của bộ gốc): chỉ đổi câu của từng task_index. Hai task_index có
thể mang cùng một câu; LeRobot / GR00T tra câu theo task_index nên vẫn đúng. Clone của clone trỏ thẳng về bộ gốc.

Bản GR00T đã chuẩn bị (`datasets/groot/<id>`): clone dựng bản của nó từ bản của bộ gốc (meta chép, `data/` `videos/` là
link) thay vì mã hóa lại video; sửa prompt thì viết lại `tasks.jsonl` / `episodes.jsonl` của các bản đó.
"""

from __future__ import annotations

import json
import os
import shutil
import stat
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from src.models.training import DatasetClone, DatasetTask, DatasetTasks, StudioConflictError, StudioInvalidError

CLONE_FILE = "meta/clone.json"
TASK_MAX = 500


def valid_dataset_id(dataset_id: str) -> bool:
    return (3 <= len(dataset_id) <= 80 and dataset_id[0].isalnum() and dataset_id.isascii()
            and all(c.isalnum() or c in "_-." for c in dataset_id) and ".." not in dataset_id)


def read_clone(dataset_dir: Path) -> dict[str, Any] | None:
    """`meta/clone.json` của bản clone ({"base", "source", "created"}); dataset thường → None."""
    try:
        data = json.loads((Path(dataset_dir) / CLONE_FILE).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) and isinstance(data.get("base"), str) else None


def _is_link(p: Path) -> bool:
    try:
        st = p.lstat()
    except OSError:
        return False
    return stat.S_ISLNK(st.st_mode) or bool(getattr(st, "st_file_attributes", 0) & 0x400)  # 0x400 = reparse point


def _link_dir(target_rel: str, link: Path) -> None:
    """Symlink tương đối; Windows không có quyền symlink thì junction (đường dẫn tuyệt đối, cần NTFS)."""
    try:
        os.symlink(target_rel, link, target_is_directory=True)
    except OSError:
        if os.name != "nt":
            raise
        import _winapi

        _winapi.CreateJunction(str((link.parent / target_rel).resolve()), str(link))


def _unlink_dir(link: Path) -> None:
    try:
        link.unlink()
    except OSError:
        os.rmdir(link)  # junction


def remove_links_and_meta(dest: Path) -> None:
    """Xóa bản clone: gỡ link (không đi vào bộ gốc), xóa `meta/` riêng và file lẻ đã chép. Thư mục thật khác `meta/`
    thì báo lỗi, không xóa gì thêm."""
    real_dirs = [p for p in dest.iterdir() if p.is_dir() and not _is_link(p) and p.name != "meta"]
    if real_dirs:
        raise StudioInvalidError(f"{real_dirs[0]} không phải link tới bộ gốc: không xóa")
    for item in dest.iterdir():
        if _is_link(item):
            _unlink_dir(item) if item.is_dir() else item.unlink()
        elif item.name == "meta":
            shutil.rmtree(item)
        elif item.is_file():
            item.unlink()
        else:
            raise StudioInvalidError(f"{item} không phải link tới bộ gốc: không xóa")
    dest.rmdir()


# ------------------------------------------------------------------------------------------------ đọc / ghi prompt
def _episode_task_index(root: Path) -> dict[int, int]:
    """task_index của từng episode, đọc từ `data/` (của bộ gốc). Một episode có nhiều task_index → lấy giá trị đầu."""
    import pyarrow.parquet as pq

    out: dict[int, int] = {}
    for f in sorted((root / "data").rglob("*.parquet")):
        t = pq.read_table(f, columns=["episode_index", "task_index"]).to_pydict()
        for ep, ti in zip(t["episode_index"], t["task_index"], strict=True):
            out.setdefault(int(ep), int(ti))
    return out


def _tasks_table(root: Path):
    import pyarrow.parquet as pq

    path = root / "meta" / "tasks.parquet"
    if not path.is_file():
        raise StudioInvalidError("dataset không có meta/tasks.parquet (cần LeRobot v3)")
    table = pq.read_table(path)
    if "task" not in table.column_names or "task_index" not in table.column_names:
        raise StudioInvalidError("meta/tasks.parquet thiếu cột task / task_index")
    return table


def read_tasks(root: Path) -> list[tuple[int, str]]:
    """[(task_index, câu)] theo thứ tự task_index, từ `meta/tasks.parquet` (pandas ghi: index `task`, cột task_index).
    Đọc bằng pyarrow: backend không có pandas."""
    t = _tasks_table(root).to_pydict()
    return sorted((int(i), str(x)) for x, i in zip(t["task"], t["task_index"], strict=True))


def _write_tasks(root: Path, texts: dict[int, str], ep_task: dict[int, int]) -> None:
    """Ghi câu mới, giữ nguyên schema + metadata pandas (LeRobot đọc bằng `pd.read_parquet`, index = câu)."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    table = _tasks_table(root)
    idx = table.column("task_index").to_pylist()
    col = table.schema.get_field_index("task")
    table = table.set_column(col, table.schema.field(col), pa.array([texts[int(i)] for i in idx],
                                                                     type=table.schema.field(col).type))
    pq.write_table(table, root / "meta" / "tasks.parquet")
    for f in sorted((root / "meta" / "episodes").rglob("*.parquet")):
        e = pq.read_table(f)
        if "tasks" not in e.column_names:
            continue
        eps, old = e.column("episode_index").to_pylist(), e.column("tasks").to_pylist()
        new = [[texts[ep_task[int(ep)]]] if int(ep) in ep_task else o for ep, o in zip(eps, old, strict=True)]
        col = e.schema.get_field_index("tasks")
        e = e.set_column(col, e.schema.field(col), pa.array(new, type=e.schema.field(col).type))
        pq.write_table(e, f)


def _write_groot_tasks(prepared: Path, texts: dict[int, str], ep_task: dict[int, int]) -> None:
    """Viết lại câu trong bản GR00T (LeRobot v2.1: `meta/tasks.jsonl`, `meta/episodes.jsonl`)."""
    meta = prepared / "meta"
    (meta / "tasks.jsonl").write_text(
        "".join(json.dumps({"task_index": i, "task": texts[i]}) + "\n" for i in sorted(texts)), encoding="utf-8")
    eps = meta / "episodes.jsonl"
    if eps.is_file():
        lines = []
        for line in eps.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            ep = int(row.get("episode_index", -1))
            if ep in ep_task:
                row["tasks"] = [texts[ep_task[ep]]]
            lines.append(json.dumps(row) + "\n")
        eps.write_text("".join(lines), encoding="utf-8")


def derive_clone_groot(dataset_dir: Path, prepared: Path, groot_root: Path) -> bool:
    """Dựng bản GR00T `prepared` (= `<clone id><hậu tố inputs>`) của một clone từ bản GR00T cùng hậu tố của bộ gốc:
    `meta/` chép rồi ghi câu prompt của clone, mục khác link. Trả True nếu dựng được; dataset không phải clone, bộ gốc
    chưa có bản GR00T hoặc đích đã có → False (job tự chuẩn bị như thường)."""
    clone = read_clone(dataset_dir)
    if not clone or prepared.exists() or not prepared.name.startswith(dataset_dir.name):
        return False
    base_prepared = groot_root / (clone["base"] + prepared.name[len(dataset_dir.name):])
    if not (base_prepared / "meta" / "modality.json").is_file():
        return False
    prepared.mkdir(parents=True)
    try:
        shutil.copytree(base_prepared / "meta", prepared / "meta")
        for item in base_prepared.iterdir():
            if item.name == "meta":
                continue
            if item.is_dir():
                target = item.resolve() if _is_link(item) else item
                _link_dir(os.path.relpath(target, prepared), prepared / item.name)
            else:
                shutil.copy2(item, prepared / item.name)
        _write_groot_tasks(prepared, dict(read_tasks(dataset_dir)), _episode_task_index(dataset_dir))
    except (OSError, StudioInvalidError):
        shutil.rmtree(prepared / "meta", ignore_errors=True)
        for item in list(prepared.iterdir()):
            _unlink_dir(item) if _is_link(item) else item.unlink(missing_ok=True)
        prepared.rmdir()
        return False
    return True


# ------------------------------------------------------------------------------------------------ service
class DatasetCloneService:
    def __init__(self, paths, index, groot_root: Path | None = None):
        """`index`: lập chỉ mục lại sau khi clone / xóa. `groot_root`: thư mục các bản GR00T đã chuẩn bị."""
        self.paths, self.index = paths, index
        self._groot_root = groot_root

    def groot_root(self) -> Path:
        if self._groot_root is not None:
            return self._groot_root
        env = os.environ.get("STUDIO_GROOT_DATASETS")
        return Path(env) if env else self.paths.datasets.parent / "groot"

    def _dir(self, dataset_id: str) -> Path:
        if not valid_dataset_id(dataset_id):
            raise StudioInvalidError("id gồm chữ, số, _, - hoặc . (3–80 ký tự, bắt đầu bằng chữ / số)")
        return self.paths.datasets / dataset_id

    def _existing(self, dataset_id: str) -> Path:
        d = self._dir(dataset_id)
        if not (d / "meta" / "info.json").is_file():
            raise StudioInvalidError(f"dataset '{dataset_id}' không có trên máy này")
        return d

    # -------------------------------------------------------------------------------------------- clone
    def clone(self, source_id: str, new_id: str) -> DatasetClone:
        src = self._existing(source_id)
        dest = self._dir(new_id)
        if dest.exists() or dest.is_symlink():
            raise StudioConflictError(f"dataset '{new_id}' đã có: chọn id khác")
        info = json.loads((src / "meta" / "info.json").read_text(encoding="utf-8"))
        if not str(info.get("codebase_version", "")).startswith("v3"):
            raise StudioInvalidError("chỉ clone được dataset LeRobot v3")
        src_clone = read_clone(src)
        base_id = src_clone["base"] if src_clone else source_id
        base = self._existing(base_id)
        if read_clone(base) is not None:
            raise StudioInvalidError(f"bộ gốc '{base_id}' lại là một clone: meta/clone.json sai")
        items = [p for p in base.iterdir() if p.name != "meta" and not p.name.startswith(".")]
        if not (base / "data").is_dir():
            raise StudioInvalidError(f"bộ gốc '{base_id}' không có data/ trên máy này")
        dest.mkdir(parents=True)
        try:
            shutil.copytree(src / "meta", dest / "meta", ignore=shutil.ignore_patterns("clone.json"))
            (dest / CLONE_FILE).write_text(json.dumps({
                "base": base_id, "source": source_id, "created": datetime.now(UTC).isoformat(timespec="seconds"),
            }, indent=2), encoding="utf-8")
            for item in items:
                rel = f"../{base_id}/{item.name}"
                if item.is_dir():
                    _link_dir(rel, dest / item.name)
                else:
                    try:
                        os.symlink(rel, dest / item.name)
                    except OSError:
                        shutil.copy2(item, dest / item.name)  # file lẻ (README...): chép
        except OSError as exc:
            shutil.rmtree(dest / "meta", ignore_errors=True)
            for item in list(dest.iterdir()) if dest.exists() else []:
                if _is_link(item):
                    _unlink_dir(item) if item.is_dir() else item.unlink()
                else:
                    item.unlink(missing_ok=True)
            if dest.exists():
                dest.rmdir()
            raise StudioInvalidError(f"không tạo được link tới bộ gốc (ổ đĩa không hỗ trợ link?): {exc}") from exc
        self._clone_groot(new_id)
        self.index.reindex()
        return DatasetClone(id=new_id, base=base_id, source=source_id, tasks=len(read_tasks(dest)))

    def _clone_groot(self, new_id: str) -> None:
        """Bộ gốc có bản GR00T nào thì dựng bản tương ứng cho clone (không mã hóa lại video)."""
        root = self.groot_root()
        base_id = (read_clone(self.paths.datasets / new_id) or {}).get("base")
        if not base_id or not root.is_dir():
            return
        for prepared in sorted(root.iterdir()):
            if prepared.name == base_id or prepared.name.startswith(base_id + "__"):
                derive_clone_groot(self.paths.datasets / new_id, root / (new_id + prepared.name[len(base_id):]), root)

    # -------------------------------------------------------------------------------------------- prompt
    def tasks(self, dataset_id: str) -> DatasetTasks:
        d = self._existing(dataset_id)
        clone = read_clone(d)
        rows = read_tasks(d)
        try:
            ep_task = _episode_task_index(d)
        except (OSError, KeyError, ValueError):
            ep_task = {}
        counts: dict[int, int] = {}
        for ti in ep_task.values():
            counts[ti] = counts.get(ti, 0) + 1
        return DatasetTasks(
            id=dataset_id, base=clone["base"] if clone else None, editable=clone is not None,
            tasks=[DatasetTask(task_index=i, task=t, episodes=counts.get(i, 0)) for i, t in rows])

    def set_tasks(self, dataset_id: str, edits: dict[int, str]) -> DatasetTasks:
        d = self._existing(dataset_id)
        if read_clone(d) is None:
            raise StudioInvalidError("đây là bộ gốc: clone ra rồi sửa prompt trên bản clone (bộ gốc giữ nguyên)")
        texts = dict(read_tasks(d))
        for i, text in edits.items():
            if i not in texts:
                raise StudioInvalidError(f"không có task_index {i}")
            text = " ".join(str(text).split())
            if not text or len(text) > TASK_MAX:
                raise StudioInvalidError(f"câu của task_index {i} trống hoặc dài quá {TASK_MAX} ký tự")
            texts[i] = text
        ep_task = _episode_task_index(d)
        _write_tasks(d, texts, ep_task)
        root = self.groot_root()
        if root.is_dir():
            for prepared in root.iterdir():
                if (prepared.name == dataset_id or prepared.name.startswith(dataset_id + "__")) \
                        and (prepared / "meta" / "modality.json").is_file() and not _is_link(prepared / "meta"):
                    _write_groot_tasks(prepared, texts, ep_task)
        self.index.reindex()
        return self.tasks(dataset_id)

    # -------------------------------------------------------------------------------------------- xóa
    def delete(self, dataset_id: str) -> None:
        """Chỉ xóa bản clone (bộ gốc không xóa từ web). Bản GR00T dựng từ clone cũng gỡ (chỉ là meta + link)."""
        d = self._existing(dataset_id)
        if read_clone(d) is None:
            raise StudioInvalidError("chỉ xóa được bản clone; bộ gốc giữ nguyên")
        remove_links_and_meta(d)
        root = self.groot_root()
        if root.is_dir():
            for prepared in list(root.iterdir()):
                if prepared.name == dataset_id or prepared.name.startswith(dataset_id + "__"):
                    if any(_is_link(p) for p in prepared.iterdir()):
                        remove_links_and_meta(prepared)
                    # bản GR00T thật (job tự chuẩn bị từ clone) có video riêng: để lại, dọn tay nếu cần
        self.index.reindex()

    def clones_of(self, base_id: str) -> list[str]:
        out = []
        for d in sorted(self.paths.datasets.iterdir()) if self.paths.datasets.is_dir() else []:
            c = read_clone(d)
            if c and c["base"] == base_id:
                out.append(d.name)
        return out

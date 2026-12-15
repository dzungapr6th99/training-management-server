"""Tác vụ do người dùng thêm từ web (bên cạnh tác vụ có sẵn trong `studio_registry.TASKS`).

Vì sao tồn tại: dataset tải lên phải thuộc một tác vụ, mà tác vụ có sẵn chỉ là của nhóm (gắp, bán hàng…). Lab khác cần
khai tác vụ của họ (tên, robot, mô tả) trước khi tải dataset. Lưu mỗi tác vụ một file `<STUDIO_DATA_ROOT>/tasks/<id>.json`
(như robot tải lên nằm ở design/<id>), chỉ mục đọc thư mục này cùng registry, nên schema DB dùng chung với backend cũ
không đổi.

Tác vụ thêm từ web chưa có sim (`sim_script` rỗng) và chưa có protocol độ bền: chạy được kiểm tra dữ liệu, huấn luyện,
kiểm tra tĩnh; test sim / kiểm tra độ bền / kiểm tra trên thiết bị cần nhóm viết sim cho tác vụ đó trước. Không đè id
của tác vụ có sẵn.
"""

from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Any

from src.models.training import StudioConflictError, StudioInvalidError, TaskCreateRequest, TaskSummary
from src.services.studio_db import StudioPaths
from src.services.studio_registry import ROBOTS, TASKS

ID_RE = re.compile(r"^[a-z0-9][a-z0-9_]{2,47}$")
TASKS_DIR = "tasks"


def tasks_dir(root: Path) -> Path:
    return root / TASKS_DIR


def load_user_tasks(root: Path | None) -> dict[str, dict[str, Any]]:
    """Tác vụ người dùng thêm, theo id. File hỏng / id trùng tác vụ có sẵn bị bỏ qua (không làm hỏng cả chỉ mục)."""
    out: dict[str, dict[str, Any]] = {}
    d = tasks_dir(root) if root is not None else None
    if d is None or not d.is_dir():
        return out
    for f in sorted(d.glob("*.json")):
        try:
            t = json.loads(f.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        tid = t.get("id") if isinstance(t, dict) else None
        if not isinstance(tid, str) or tid != f.stem or tid in TASKS or not ID_RE.match(tid):
            continue
        out[tid] = {
            "name": str(t.get("name") or tid), "robot_id": t.get("robot_id"), "status": "active",
            "description": t.get("description"), "levels": [], "splits": [], "seeds": {}, "sim_script": None,
        }
    return out


class TaskStore:
    """Thêm tác vụ từ web. Lỗi: `StudioInvalidError` 400, `StudioConflictError` 409, `StudioUnavailableError` 503."""

    def __init__(self, paths: StudioPaths, index, robots=None):
        """`index`: chỉ mục để lập lại sau khi thêm. `robots`: hàm trả id robot đang có (mặc định đọc chỉ mục)."""
        self.paths, self.index = paths, index
        self._robots = robots

    def _robot_ids(self) -> set[str]:
        if self._robots is not None:
            return set(self._robots())
        with self.paths.session() as con:
            return {r[0] for r in con.execute("SELECT id FROM robot WHERE hidden=0")} | set(ROBOTS)

    def known_ids(self) -> set[str]:
        """Mọi id tác vụ dùng được (có sẵn + người dùng thêm), cho dataset tải lên."""
        return set(TASKS) | set(load_user_tasks(self.paths.data_root))

    def create(self, req: TaskCreateRequest) -> TaskSummary:
        root = self.paths.require_root()
        if not ID_RE.match(req.id):
            raise StudioInvalidError("id gồm chữ thường, số hoặc _, 3–48 ký tự, bắt đầu bằng chữ / số")
        if req.id in TASKS or (tasks_dir(root) / f"{req.id}.json").exists():
            raise StudioConflictError(f"tác vụ '{req.id}' đã có: chọn id khác")
        if req.robot_id not in self._robot_ids():
            raise StudioInvalidError(f"robot '{req.robot_id}' không có: thêm robot trước (màn Robot › Thêm robot)")
        d = tasks_dir(root)
        d.mkdir(parents=True, exist_ok=True)
        data = {"id": req.id, "name": req.name.strip(), "robot_id": req.robot_id,
                "description": (req.description or "").strip() or None,
                "created_at": time.strftime("%Y-%m-%dT%H:%M:%S")}
        tmp = d / f".{req.id}.json.tmp"
        tmp.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
        tmp.replace(d / f"{req.id}.json")  # ghi trọn rồi mới hiện: chỉ mục không đọc file viết dở
        self.index.reindex()
        return TaskSummary(id=req.id, name=data["name"], robot_id=req.robot_id, status="active",
                           description=data["description"], levels=[], splits=[], seeds={}, sim_script=None,
                           n_datasets=0, n_evals=0)

"""Robot / model do người dùng quản lý (tạo, sửa, xoá, khôi phục) và gán vào robot (ADR-012, spec 001 US2).

Chép từ `apps/Training-Management-Server/backend/app/manage.py` và route `assign` của `main.py` (bản cũ giữ nguyên).
Bảng chỉ mục (robot, model) dựng lại mỗi lần reindex, nên quyết định của người dùng nằm ở `robot_user` / `model_user`:
  * custom=1  -> mục người dùng tạo (robot: asset trong design/<dir>/; model: thư mục pretrained_model đăng ký tay)
  * custom=0  -> chỉnh sửa đè lên mục đã lập chỉ mục (robot registry hoặc checkpoint trên đĩa)
  * hidden=1  -> "đã xoá": ẩn khỏi app, khôi phục được. Module này KHÔNG BAO GIỜ xoá file trên đĩa.

Khác bản cũ: mốc đường dẫn từ cấu hình (`REPO` → STUDIO_ASSETS_ROOT, `DESIGN` → <assets>/design, `ROOT` →
STUDIO_DATA_ROOT); đúng một thông báo đổi câu chữ (FR-007a.1, path model ngoài gốc dữ liệu). Mọi chuỗi khác giữ nguyên.
"""

from __future__ import annotations

import json
import re
import shutil
import time
from collections.abc import Callable
from functools import wraps
from typing import Any

from src.models.training import StudioConflictError, StudioIncompatibleError, StudioInvalidError
from src.services.studio_db import StudioPaths, jdump, jload, one
from src.services.studio_indexer import MODEL_EDIT, ROBOT_FIELDS, StudioIndex, read_model_dir
from src.services.studio_repository import compat_dataset, compat_model, robot_configured

# Đánh dấu thư mục design/<id> do web tạo (tải gói mô tả robot). Chỉ thư mục có dấu này, đúng id, mới bị xóa cùng robot;
# thư mục có sẵn / chép tay không bao giờ bị xóa.
UPLOAD_MARKER = ".uploaded.json"

ID_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{1,40}$")
USD_EXT = (".usd", ".usda", ".usdc", ".usdz")
ROBOT_STATUS = ("active", "design", "component", "deprecated")
MODEL_STATUS = ("final", "intermediate", "custom", "archived")
# FR-007a.1: bản cũ nói "path phải nằm trong training-management-server/"
MODEL_PATH_OUTSIDE_ROOT = "path phải nằm trong thư mục gốc dữ liệu đã cấu hình (STUDIO_DATA_ROOT)"

Invalid = StudioInvalidError
Conflict = StudioConflictError


def now():
    return time.strftime("%Y-%m-%dT%H:%M:%S")


def _slug(s):
    return re.sub(r"[^a-z0-9]+", "-", s.lower()).strip("-")[:40] or "model"


def _user_row(con, table, id_):
    # `table` chỉ là "robot_user" / "model_user" (hằng trong module này)
    return one(con, f"SELECT * FROM {table} WHERE id=?", (id_,))


def _check_refs(con, robot_id, dataset_id):
    if robot_id and not con.execute("SELECT 1 FROM robot WHERE id=? AND hidden=0", (robot_id,)).fetchone():
        raise Invalid(f"robot '{robot_id}' không tồn tại")
    if dataset_id and not con.execute("SELECT 1 FROM dataset WHERE id=?", (dataset_id,)).fetchone():
        raise Invalid(f"dataset '{dataset_id}' không tồn tại")


def _notifies(fn):
    """Ghi xong (không lỗi) thì báo `on_change`: đồng bộ phần người dùng nhập lên Neon ngay (`user_layer_sync.py`)."""

    @wraps(fn)
    def wrapper(self, *args, **kwargs):
        out = fn(self, *args, **kwargs)
        if self.on_change is not None:
            self.on_change()
        return out

    return wrapper


class StudioManage:
    """Hiện thực `StudioManager`. Mỗi thao tác ghi xong gọi `reindex()` như bản cũ (trừ `assign`)."""

    def __init__(self, paths: StudioPaths, index: StudioIndex):
        self.paths = paths
        self.index = index
        self.on_change: Callable[[], Any] | None = None

    # ------------------------------------------------------------------------------------------- kiểm đầu vào
    def _file_under(self, base, rel, exts, label):
        """Resolve `rel` (relative to `base`) and require an existing file inside the design folder with one of `exts`.

        Như bản cũ sau PR #27 (Dũng, `d488ae9`): file phải nằm trong thư mục design của robot (trước: trong cả dự án), câu
        lỗi ghi `design/<thư mục>` dạng `/`.
        """
        self.paths.require_assets()
        if not rel or not str(rel).strip():
            raise Invalid(f"{label} là bắt buộc")
        p = (base / str(rel).strip().replace("\\", "/")).resolve()
        try:
            p.relative_to(base.resolve())
        except ValueError:
            raise Invalid(f"{label}: đường dẫn phải nằm trong thư mục design của robot") from None
        if not p.is_file():
            try:
                where = base.resolve().relative_to(self.paths.design.resolve()).as_posix()
            except ValueError:
                where = base.resolve().as_posix()
            raise Invalid(f"{label}: không tìm thấy file '{rel}' trong design/{where}")
        if not p.name.lower().endswith(exts):
            raise Invalid(f"{label}: phải là file {'/'.join(exts)}")
        return str(rel).strip().replace("\\", "/")

    def validate_robot_data(self, data, require_assets=True, require_usd=True):
        """Validate the editable robot fields; return a cleaned dict. `require_usd=False`: robot tải lên chỉ có URDF
        (chưa chuyển sang USD) vẫn tạo được, nhưng chưa chạy được trong sim."""
        out = dict(data)
        if "name" in out and not str(out["name"] or "").strip():
            raise Invalid("tên robot là bắt buộc")
        if "status" in out and out["status"] not in ROBOT_STATUS:
            raise Invalid(f"status phải là một trong {ROBOT_STATUS}")
        for k in ("state_dim", "action_dim"):
            if out.get(k) is not None and (not isinstance(out[k], int) or out[k] < 1 or out[k] > 512):
                raise Invalid(f"{k} phải là số nguyên 1–512 hoặc để trống")
        if "cameras" in out:
            cams = out["cameras"] or []
            if not all(isinstance(c, str) and re.match(r"^[A-Za-z0-9_]+$", c) for c in cams):
                raise Invalid("tên camera chỉ gồm chữ, số, _")
            out["cameras"] = cams
        dd = out.get("design_dir")
        assets_given = any(k in out for k in ("urdf", "usd", "usd_ros"))
        if require_assets or assets_given or dd:
            if not dd:
                raise Invalid("design_dir (thư mục trong design/) là bắt buộc để khai báo URDF/USD")
            design = self.paths.design.resolve()
            base = (self.paths.design / dd).resolve()
            try:
                base.relative_to(design)
            except ValueError:
                raise Invalid("design_dir phải nằm trong design/") from None
            if not base.is_dir():
                raise Invalid(f"design/{dd} không tồn tại")
            if require_assets or "urdf" in out:
                out["urdf"] = self._file_under(base, out.get("urdf"), (".urdf",), "URDF")
            if (require_assets and require_usd) or "usd" in out:
                out["usd"] = self._file_under(base, out.get("usd"), USD_EXT, "USD")
            if out.get("usd_ros"):
                out["usd_ros"] = self._file_under(base, out["usd_ros"], USD_EXT, "USD có ROS")
            elif "usd_ros" in out:
                out["usd_ros"] = None  # optional: null is allowed
        return out

    # ------------------------------------------------------------------------------------------- robots
    @_notifies
    def create_robot(self, data: dict[str, Any], require_usd: bool = True) -> str:
        if not ID_RE.match(data.get("id") or ""):
            raise Invalid("id gồm chữ thường, số, _ hoặc - (2–41 ký tự)")
        # unset optional fields are simply absent
        given = {k: v for k, v in data.items() if k != "id" and (v is not None or k == "usd_ros")}
        clean = self.validate_robot_data(given, require_assets=True, require_usd=require_usd)
        if not str(clean.get("name") or "").strip():
            raise Invalid("tên robot là bắt buộc")
        clean.setdefault("status", "design")
        clean.setdefault("kind", "other")
        with self.paths.session() as con:
            if con.execute("SELECT 1 FROM robot WHERE id=?", (data["id"],)).fetchone() or _user_row(
                con, "robot_user", data["id"]
            ):
                raise Conflict(f"robot '{data['id']}' đã tồn tại")
            con.execute(
                "INSERT INTO robot_user (id, data, hidden, custom, updated) VALUES (?,?,0,1,?)",
                (data["id"], jdump(clean), now()),
            )
        self.index.reindex()
        return data["id"]

    @_notifies
    def update_robot(self, robot_id: str, patch: dict[str, Any]) -> str | None:
        rid = robot_id
        with self.paths.session() as con:
            exists = con.execute("SELECT 1 FROM robot WHERE id=?", (rid,)).fetchone()
            if not exists:
                return None
            u = _user_row(con, "robot_user", rid)
            custom = bool(u and u["custom"])
            cur = robot_configured(con, rid)
            merged = {**cur, **patch}
            # urdf and usd must never be cleared; usd_ros may be null
            for k in ("urdf", "usd"):
                if k in patch and not (patch[k] or "").strip():
                    raise Invalid(f"{k.upper()} là bắt buộc, không thể để trống")
            check = {
                k: merged.get(k)
                for k in ("name", "status", "state_dim", "action_dim", "cameras", "design_dir", "urdf", "usd", "usd_ros")
                if k in merged and (merged.get(k) is not None or k in patch or k not in ("urdf", "usd", "usd_ros"))
            }
            # only re-validate assets when the user touched them (or the robot is custom, which must always be complete)
            touched = any(k in patch for k in ("urdf", "usd", "usd_ros", "design_dir"))
            clean = self.validate_robot_data(
                check, require_assets=custom or touched and bool(merged.get("urdf") or merged.get("usd"))
            )
            # free-text fields pass through
            edits = {k: (clean[k] if k in clean else patch[k]) for k in patch if k in ROBOT_FIELDS}
            data = {**(jload(u["data"], {}) if u else {}), **edits}
            if u:
                con.execute("UPDATE robot_user SET data=?, updated=? WHERE id=?", (jdump(data), now(), rid))
            else:
                con.execute(
                    "INSERT INTO robot_user (id, data, hidden, custom, updated) VALUES (?,?,0,0,?)",
                    (rid, jdump(data), now()),
                )
        self.index.reindex()
        return rid

    def _delete_uploaded_files(self, rid: str, data: dict[str, Any]) -> bool:
        """Robot tải lên từ web: xóa design/<id> (có dấu UPLOAD_MARKER đúng id). Thư mục khác giữ nguyên."""
        if data.get("design_dir") != rid:
            return False
        try:
            folder = self.paths.design / rid
            marker = json.loads((folder / UPLOAD_MARKER).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return False
        if not isinstance(marker, dict) or marker.get("robot_id") != rid:
            return False
        shutil.rmtree(folder, ignore_errors=True)
        return not folder.exists()

    @_notifies
    def delete_robot(self, robot_id: str) -> str | None:
        """Custom robots are removed from the studio; built-in ones are hidden (restorable). Files on disk are kept, except a
        web-uploaded robot's own design/<id> folder (UPLOAD_MARKER), which is deleted with it (`removed_with_files`)."""
        rid = robot_id
        with self.paths.session() as con:
            if not con.execute("SELECT 1 FROM robot WHERE id=?", (rid,)).fetchone():
                return None
            u = _user_row(con, "robot_user", rid)
            con.execute("DELETE FROM assignment WHERE robot_id=?", (rid,))
            if u and u["custom"]:
                con.execute("DELETE FROM robot_user WHERE id=?", (rid,))
                mode = "removed_with_files" if self._delete_uploaded_files(rid, jload(u["data"], {})) else "removed"
            else:
                if u:
                    con.execute("UPDATE robot_user SET hidden=1, updated=? WHERE id=?", (now(), rid))
                else:
                    con.execute(
                        "INSERT INTO robot_user (id, data, hidden, custom, updated) VALUES (?,?,1,0,?)", (rid, "{}", now())
                    )
                mode = "hidden"
        self.index.reindex()
        return mode

    @_notifies
    def restore_robot(self, robot_id: str) -> str | None:
        rid = robot_id
        with self.paths.session() as con:
            u = _user_row(con, "robot_user", rid)
            if not u or not u["hidden"]:
                return None
            con.execute("UPDATE robot_user SET hidden=0, updated=? WHERE id=?", (now(), rid))
        self.index.reindex()
        return rid

    @_notifies
    def assign(self, robot_id: str, slot: str, ref_id: str | None, note: str | None) -> bool | None:
        """Gán / bỏ gán dataset hoặc model cho robot, ghi lịch sử. Không reindex (như bản cũ)."""
        rid = robot_id
        if slot not in ("dataset", "model"):
            raise Invalid("slot phải là 'dataset' hoặc 'model'")
        with self.paths.session() as con:
            r = one(con, "SELECT * FROM robot WHERE id=? AND hidden=0", (rid,))
            if not r:
                return None
            ts = now()
            if ref_id is None:
                con.execute("DELETE FROM assignment WHERE robot_id=? AND slot=?", (rid, slot))
            else:
                if slot == "dataset":
                    x = one(con, "SELECT * FROM dataset WHERE id=?", (ref_id,))
                    problems = compat_dataset(con, r, x) if x else ["dataset không tồn tại"]
                else:
                    x = one(con, "SELECT * FROM model WHERE id=?", (ref_id,))
                    if x:
                        from src.services.training_inputs import model_input_metadata

                        x.update(model_input_metadata(self.paths.data_root, x))
                    problems = compat_model(con, r, x) if x else ["model không tồn tại"]
                if problems:
                    raise StudioIncompatibleError(problems)
                con.execute("INSERT OR REPLACE INTO assignment VALUES (?,?,?,?,?)", (rid, slot, ref_id, note, ts))
            con.execute(
                "INSERT INTO assignment_history (robot_id, slot, ref_id, note, at) VALUES (?,?,?,?,?)",
                (rid, slot, ref_id, note, ts),
            )
        return True

    # ------------------------------------------------------------------------------------------- models
    @_notifies
    def register_model(self, data: dict[str, Any]) -> str:
        name = (data.get("name") or "").strip()
        if not name:
            raise Invalid("tên model là bắt buộc")
        rel = (data.get("path") or "").strip().replace("\\", "/")
        if not rel:
            raise Invalid("path (thư mục pretrained_model) là bắt buộc")
        root = self.paths.require_root().resolve()
        p = (root / rel).resolve()
        try:
            p.relative_to(root)
        except ValueError:
            raise Invalid(MODEL_PATH_OUTSIDE_ROOT) from None
        info = read_model_dir(p) if p.is_dir() else None
        if not info:
            raise Invalid("path không phải thư mục model LeRobot (cần config.json, thường là .../pretrained_model)")
        status = data.get("status") or "custom"
        if status not in MODEL_STATUS:
            raise Invalid(f"status phải là một trong {MODEL_STATUS}")
        with self.paths.session() as con:
            _check_refs(con, data.get("robot_id"), data.get("dataset_id"))
            mid = "custom/" + _slug(name)
            if con.execute("SELECT 1 FROM model WHERE id=?", (mid,)).fetchone() or _user_row(con, "model_user", mid):
                raise Conflict(f"model '{mid}' đã tồn tại; đổi tên khác")
            con.execute(
                "INSERT INTO model_user (id, data, hidden, custom, updated) VALUES (?,?,0,1,?)",
                (
                    mid,
                    jdump(
                        {
                            "path": str(p.relative_to(root)).replace("\\", "/"),
                            "name": name,
                            "notes": data.get("notes"),
                            "robot_id": data.get("robot_id"),
                            "dataset_id": data.get("dataset_id"),
                            "status": status,
                        }
                    ),
                    now(),
                ),
            )
        self.index.reindex()
        return mid

    @_notifies
    def update_model(self, model_id: str, patch: dict[str, Any]) -> str | None:
        mid = model_id
        allowed = {k: patch[k] for k in MODEL_EDIT if k in patch}
        if "status" in allowed and allowed["status"] not in MODEL_STATUS:
            raise Invalid(f"status phải là một trong {MODEL_STATUS}")
        if "name" in allowed and not (allowed["name"] or "").strip():
            raise Invalid("tên model không được để trống")
        with self.paths.session() as con:
            if not con.execute("SELECT 1 FROM model WHERE id=?", (mid,)).fetchone():
                return None
            _check_refs(con, allowed.get("robot_id"), allowed.get("dataset_id"))
            u = _user_row(con, "model_user", mid)
            data = {**(jload(u["data"], {}) if u else {}), **allowed}
            if u:
                con.execute("UPDATE model_user SET data=?, updated=? WHERE id=?", (jdump(data), now(), mid))
            else:
                con.execute(
                    "INSERT INTO model_user (id, data, hidden, custom, updated) VALUES (?,?,0,0,?)",
                    (mid, jdump(data), now()),
                )
        self.index.reindex()
        return mid

    @_notifies
    def delete_model(self, model_id: str) -> str | None:
        mid = model_id
        with self.paths.session() as con:
            if not con.execute("SELECT 1 FROM model WHERE id=?", (mid,)).fetchone():
                return None
            u = _user_row(con, "model_user", mid)
            con.execute("DELETE FROM assignment WHERE slot='model' AND ref_id=?", (mid,))
            if u and u["custom"]:
                con.execute("DELETE FROM model_user WHERE id=?", (mid,))
                mode = "removed"
            else:
                if u:
                    con.execute("UPDATE model_user SET hidden=1, updated=? WHERE id=?", (now(), mid))
                else:
                    con.execute(
                        "INSERT INTO model_user (id, data, hidden, custom, updated) VALUES (?,?,1,0,?)", (mid, "{}", now())
                    )
                mode = "hidden"
        self.index.reindex()
        return mode

    @_notifies
    def restore_model(self, model_id: str) -> str | None:
        mid = model_id
        with self.paths.session() as con:
            u = _user_row(con, "model_user", mid)
            if not u or not u["hidden"]:
                return None
            con.execute("UPDATE model_user SET hidden=0, updated=? WHERE id=?", (now(), mid))
        self.index.reindex()
        return mid

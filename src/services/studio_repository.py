"""Đọc DB riêng của Training app (ADR-012) — hiện thực `DatasetRepository`.

Vì sao tồn tại: backend mới dùng DB riêng (`STUDIO_DB_PATH`, spec FR-015), mở ở
chế độ read-only cho mọi endpoint đọc (FR-016). Chưa có DB thì báo "chưa có chỉ
mục" (503), không tạo file. Query giữ y như route gốc (`backend/app/main.py`:
`datasets`, `dataset_detail`).

Mẫu cho các route chuyển sau: một hàm public = một use case, trả Pydantic model
từ `src.models`, không trả dict thô.
"""

from __future__ import annotations

import json
import os
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any

from src.models.training import (
    DatasetDetail,
    DatasetSummary,
    DesignDir,
    EvalCompare,
    EvalRun,
    JobDetail,
    JobEstimates,
    JobSummary,
    ModelDetail,
    ModelSummary,
    Overview,
    RateRange,
    RobotDetail,
    RobotSummary,
    RunDetail,
    SimRate,
    TaskSummary,
    TrainRate,
    TrainRun,
    TrainRunRef,
)
from src.services.data_check import check_dataset
from src.services.dataset_origin import read_origin
from src.services.policy_commands import resume_info
from src.services.studio_db import StudioPaths, jload, one, rows, unusable_db_as_unavailable
from src.services.studio_indexer import phase_report
from src.services.studio_registry import ROBOTS, TASK_CAPABILITIES

_JSON_FIELDS = ("cameras", "feature_names", "stats", "features", "sensors")
USD_EXT = (".usd", ".usda", ".usdc", ".usdz")  # như backend/app/manage.py


def _decode(row: sqlite3.Row) -> dict[str, Any]:
    data = dict(row)
    for key in _JSON_FIELDS:
        if key in data:
            data[key] = jload(data[key])
    return data


def _validation_scores(data_root: Path | None, runs: set[Any]) -> dict[tuple[str, str], float]:
    """Val loss từng checkpoint theo (run, checkpoint), đọc từ results/validation/<run>.json do job validate ghi."""
    out: dict[tuple[str, str], float] = {}
    if data_root is None:
        return out
    for run in runs:
        if not isinstance(run, str) or "/" in run or "\\" in run or run.startswith("."):
            continue
        try:
            data = json.loads((data_root / "results" / "validation" / f"{run}.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        for sc in (data.get("scores") or []) if isinstance(data, dict) else []:
            loss, ck = sc.get("val_loss"), sc.get("checkpoint")
            if isinstance(loss, (int, float)) and isinstance(ck, str):
                out[(run, ck)] = float(loss)
    return out


def _best_validation(con: sqlite3.Connection) -> dict[str, dict[str, dict[str, Any]]]:
    """Theo dataset huấn luyện, rồi theo loại model: checkpoint có val loss thấp nhất qua các job `validate` đã xong (run →
    dataset, loại model qua `train_run`). Tách theo loại model vì val loss của ACT và SmolVLA tính khác nhau, không so
    được với nhau. Chỉ đọc kết quả job đã ghi; không có job validate thì dataset không có mục."""
    try:
        runs = {r["id"]: (r["dataset_id"], r["model_type"] or "?") for r in
                con.execute("SELECT id, dataset_id, model_type FROM train_run")}
        jobs = con.execute("SELECT params, result FROM job WHERE type='validate' AND status='succeeded'").fetchall()
    except sqlite3.OperationalError:  # DB cũ chưa có bảng job / train_run
        return {}
    out: dict[str, dict[str, dict[str, Any]]] = {}
    for job in jobs:
        params, result = jload(job["params"], {}) or {}, jload(job["result"], {}) or {}
        best = result.get("best") or {}
        loss, run = best.get("val_loss"), params.get("run")
        if not isinstance(loss, (int, float)) or run not in runs:
            continue
        ds, mtype = runs[run]
        cur = out.setdefault(ds, {}).get(mtype)
        if cur is None or loss < cur["val_loss"]:
            out[ds][mtype] = {"val_loss": float(loss), "run": run, "model_type": mtype,
                              "checkpoint": best.get("checkpoint"),
                              "validation": result.get("validation") or params.get("validation"),
                              "holdout": params.get("holdout")}
    return out


# ---------------------------------------------------------------------------- field thêm theo frontend của Khoa
# Gộp dev 17/11 (spec FR-001 chốt B, FR-007b): chỉ THÊM field, không đổi giá trị field nào của bản cũ.
IN_SCOPE_ROBOT_KINDS = ("arm",)  # PRD Non-goal 5: chỉ cánh tay robot (như Khoa)


def _in_scope(kind: str | None) -> bool:
    return kind in IN_SCOPE_ROBOT_KINDS


def _with_origin(d: dict, root: Path | None) -> dict:
    """Split / dải seed từ `meta/studio.json` của dataset (ADR-015). Không có data root hoặc file → để trống (không rõ)."""
    if root is not None and d.get("path"):
        origin = read_origin(root / d["path"]) or {}
        d.update({k: origin[k] for k in ("split", "seed_first", "seed_last", "randomize") if k in origin})
        from src.services.dataset_clone import read_clone

        d["base"] = (read_clone(root / d["path"]) or {}).get("base")
    return d


def _with_data_check(d: dict) -> dict:
    """`data_check` từ thống kê chuẩn hóa trong chỉ mục (cùng luật với cổng 1 và việc chặn job train)."""
    d["data_check"] = check_dataset(d["id"], jload(d.get("stats")) if isinstance(d.get("stats"), str) else d.get("stats"))
    return d


def _model_usage(con, m: dict) -> dict:
    m["n_evals"] = con.execute("SELECT COUNT(*) c FROM eval_run WHERE model_id=?", (m["id"],)).fetchone()["c"]
    m["assigned_to"] = [
        u["robot_id"] for u in rows(con, "SELECT robot_id FROM assignment WHERE slot='model' AND ref_id=?", (m["id"],))
    ]
    return m


def _robot_usage(con, r: dict) -> dict:
    r["n_datasets"] = con.execute("SELECT COUNT(*) c FROM dataset WHERE robot_id=?", (r["id"],)).fetchone()["c"]
    r["n_models"] = con.execute("SELECT COUNT(*) c FROM model WHERE robot_id=? AND hidden=0", (r["id"],)).fetchone()["c"]
    r["assignment"] = {
        a["slot"]: a["ref_id"] for a in rows(con, "SELECT slot, ref_id FROM assignment WHERE robot_id=?", (r["id"],))
    }
    return r


def _task_usage(con, t: dict) -> dict:
    t["n_datasets"] = con.execute("SELECT COUNT(*) c FROM dataset WHERE task_id=?", (t["id"],)).fetchone()["c"]
    t["n_evals"] = con.execute("SELECT COUNT(*) c FROM eval_run WHERE task_id=?", (t["id"],)).fetchone()["c"]
    kind = one(con, "SELECT kind FROM robot WHERE id=?", (t.get("robot_id"),))
    t["in_scope"] = kind is not None and _in_scope(kind["kind"])
    return t


# ---------------------------------------------------------------------------- chép từ backend/app/main.py (giữ nguyên)
def _fix_robot(r: dict) -> dict:
    r["cameras"] = jload(r.get("cameras"), [])
    r["sensors"] = jload(r.get("sensors"), {})
    r["embodiment"] = jload(r.get("embodiment"))
    return r


def _fix_dataset(d: dict) -> dict:
    for k in _JSON_FIELDS:
        d[k] = jload(d.get(k))
    return d


def _fix_model(m: dict) -> dict:
    m["cameras"] = jload(m.get("cameras"), [])
    return m


def _fix_run(r: dict) -> dict:
    r["checkpoints"] = jload(r.get("checkpoints"), [])
    r["finished"] = None if r.get("finished") is None else bool(r["finished"])
    return r


def _fix_job(j: dict) -> dict:
    j["command"] = jload(j.get("command"))
    j["params"] = jload(j.get("params"), {})
    j["result"] = jload(j.get("result"))
    j["gpu"] = bool(j.get("gpu"))
    return j


def _with_live_steps(j: dict, data_root: Path | None) -> dict:
    """Job nhiều bước đang chạy (vd kiểm tra trên thiết bị): gắn `result = {"steps": [...], "live": true}` đọc từ
    `status.json` mà `flow_runner` ghi sau mỗi bước (`params.status`, tương đối với STUDIO_DATA_ROOT), để web thấy
    tiến độ thật trong lúc chạy. Khi job kết thúc, `StudioJobs._finish` ghi `result` thật và hàm này không đụng tới.
    Thiếu file, file hỏng hay đường dẫn ra ngoài data root: để nguyên `result`, không báo lỗi (chỉ là phần thêm)."""
    if j.get("status") != "running" or j.get("result") is not None or data_root is None:
        return j
    rel = (j.get("params") or {}).get("status")
    if not isinstance(rel, str) or not rel:
        return j
    root = data_root.resolve()
    path = (root / rel).resolve()
    if not path.is_relative_to(root):
        return j
    try:
        steps = json.loads(path.read_text(encoding="utf-8")).get("steps")
    except (OSError, ValueError, AttributeError):
        return j
    if isinstance(steps, list):
        j["result"] = {"steps": steps, "live": True}
    return j


def _assets(r: dict) -> dict:
    """The three Isaac Sim assets of a robot. urdf and usd are required; usd_ros (USD with the ROS 2 graph) is optional."""
    a = {"urdf": r.get("urdf"), "usd": r.get("usd"), "usd_ros": r.get("usd_ros")}
    r["assets"] = a
    r["assets_complete"] = bool(a["urdf"] and a["usd"])
    r["missing_assets"] = [k for k in ("urdf", "usd") if not a[k]]
    return r


def compat_dataset(con, robot: dict, ds: dict) -> list[str]:
    problems = []
    if ds["robot_id"] != robot["id"]:
        problems.append(f"dataset thuộc robot '{ds['robot_id']}', không phải '{robot['id']}'")
    if robot["state_dim"] and ds["state_dim"] and robot["state_dim"] != ds["state_dim"]:
        problems.append(f"state {ds['state_dim']}-D ≠ robot {robot['state_dim']}-D")
    if robot["action_dim"] and ds["action_dim"] and robot["action_dim"] != ds["action_dim"]:
        problems.append(f"action {ds['action_dim']}-D ≠ robot {robot['action_dim']}-D")
    if ds["status"] in ("superseded",):
        problems.append("dataset là bản cũ đã được thay thế")
    return problems


def compat_model(con, robot: dict, m: dict) -> list[str]:
    problems = []
    if not m["robot_id"]:
        problems.append("model chưa gắn robot nào (bấm Sửa model để chọn robot hoặc dataset)")
    elif m["robot_id"] != robot["id"]:
        problems.append(f"model thuộc robot '{m['robot_id']}', không phải '{robot['id']}'")
    if robot["state_dim"] and m["state_dim"] and robot["state_dim"] != m["state_dim"]:
        problems.append(f"state {m['state_dim']}-D ≠ robot {robot['state_dim']}-D")
    if robot["action_dim"] and m["action_dim"] and robot["action_dim"] != m["action_dim"]:
        problems.append(f"action {m['action_dim']}-D ≠ robot {robot['action_dim']}-D")
    # Giữ nguyên văn bản cũ (spec FR-003, FR-007). Lưu ý hành vi của bản cũ: khi `cameras` đã được giải JSON thành
    # list (chi tiết robot, chi tiết model), `jload(list)` trả `[]` nên KHÔNG kiểm camera; chỉ khi gán (`assign`, hàng
    # thô) mới kiểm. Sửa hành vi này là thay đổi nghiệp vụ, ngoài phạm vi lần chuyển.
    if m.get("inputs"):
        from src.services.training_inputs import robot_sensor_ids

        missing = set(m["root_sensors"]) - robot_sensor_ids(robot)
        if missing:
            problems.append("Robot thiếu sensor: " + ", ".join(sorted(missing)))
        return problems
    rc = set(jload(robot.get("cameras"), []))
    mc = set(jload(m.get("cameras"), []))
    if rc and mc and rc != mc:
        problems.append(f"camera model {sorted(mc)} ≠ robot {sorted(rc)}")
    return problems


def robot_configured(con, rid: str) -> dict:
    """Registry defaults + user overrides = the values the form edits (kept even when a file is currently missing)."""
    u = one(con, "SELECT * FROM robot_user WHERE id=?", (rid,))
    base = dict(ROBOTS.get(rid, {}))
    if u:
        base.update(jload(u["data"], {}))
    return base


def _range(values: list[float]) -> dict[str, float] | None:
    if not values:
        return None
    v = sorted(values)
    mid = v[len(v) // 2] if len(v) % 2 else (v[len(v) // 2 - 1] + v[len(v) // 2]) / 2
    return {"n": len(v), "low": round(v[0], 3), "median": round(mid, 3), "high": round(v[-1], 3)}


def _job_seconds(row: sqlite3.Row) -> float | None:
    try:
        return (datetime.fromisoformat(row["ended"]) - datetime.fromisoformat(row["started"])).total_seconds()
    except (TypeError, ValueError):
        return None


def _estimates(con: sqlite3.Connection) -> JobEstimates:
    """Căn cứ ước lượng từ lần chạy trước: train (`train_run` đã xong: giờ chạy / số bước, theo robot của dataset + loại
    model), chấm validation (job `validate` xong), test sim (job `simtest` xong: thời gian / số lượt đã chạy, theo tác vụ)."""
    train: dict[tuple[str | None, str], list[float]] = {}
    for r in con.execute(
        "SELECT t.model_type, t.steps, t.wall_hours, d.robot_id FROM train_run t LEFT JOIN dataset d ON d.id = t.dataset_id "
        "WHERE t.finished = 1 AND t.wall_hours > 0 AND t.steps > 0"
    ):
        train.setdefault((r["robot_id"], r["model_type"]), []).append(r["wall_hours"] * 3600 / r["steps"])
    validate, sim, gen = [], {}, {}
    for r in con.execute("SELECT type, params, result, started, ended FROM job WHERE status = 'succeeded' AND "
                         "type IN ('validate', 'simtest', 'generate', 'generate-shelf')"):
        secs = _job_seconds(r)
        if not secs:
            continue
        if r["type"] == "validate":
            validate.append(secs / 60)
            continue
        params = jload(r["params"]) or {}
        if r["type"] == "simtest":
            task = params.get("task_id")
            done = (jload(r["result"]) or {}).get("n_episodes")
            if task and done:
                sim.setdefault(task, []).append(secs / done)
        elif r["type"] == "generate":
            task = params.get("task_id")
            count = 2 * (int(params.get("clean") or 0) + int(params.get("dart") or 0))
            if task and count > 0:
                gen.setdefault(task, []).append(secs / count)
        elif r["type"] == "generate-shelf":
            count = int(params.get("demos") or 0)
            if count > 0:
                gen.setdefault("franka_shelf_pick", []).append(secs / count)
    return JobEstimates(
        train_step_seconds=[TrainRate(robot_id=k[0], model_type=k[1], **_range(v)) for k, v in sorted(
            train.items(), key=lambda kv: (kv[0][0] or "", kv[0][1]))],
        validate_minutes=RateRange(**_range(validate)) if validate else None,
        sim_episode_seconds=[SimRate(task_id=k, **_range(v)) for k, v in sorted(sim.items())],
        generate_episode_seconds=[SimRate(task_id=k, **_range(v)) for k, v in sorted(gen.items())],
    )


class SqliteStudioRepository:
    """Đọc DB riêng của backend mới, chỉ đọc."""

    def __init__(self, paths: StudioPaths):
        self.paths = paths

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        # StudioUnavailableError nếu thiếu cấu hình / chưa có DB / DB hỏng / thiếu schema
        con = self.paths.connect_ro()
        try:
            with unusable_db_as_unavailable(self.paths.require_db()):
                yield con
        finally:
            con.close()

    def list_datasets(
        self, robot: str | None = None, task: str | None = None, include_old: bool = True
    ) -> list[DatasetSummary]:
        sql, args = "SELECT * FROM dataset WHERE 1=1", []
        if robot:
            sql += " AND robot_id=?"
            args.append(robot)
        if task:
            sql += " AND task_id=?"
            args.append(task)
        if not include_old:
            sql += " AND status='ok'"
        sql += " ORDER BY (status='ok') DESC, id"
        with self._connect() as con:
            best = _best_validation(con)
            return [DatasetSummary.model_validate({**_with_origin(_with_data_check(_decode(r)), self.paths.data_root),
                                                   "best_validation": best.get(r["id"])})
                    for r in con.execute(sql, args)]

    def get_dataset(self, dataset_id: str) -> DatasetDetail | None:
        with self._connect() as con:
            row = con.execute("SELECT * FROM dataset WHERE id=?", (dataset_id,)).fetchone()
            if row is None:
                return None
            runs = con.execute(
                "SELECT id, model_type, steps, final_loss FROM train_run WHERE dataset_id=?", (dataset_id,)
            ).fetchall()
            detail = _with_origin(_with_data_check(_decode(row)), self.paths.data_root)
            detail["trained_runs"] = [TrainRunRef.model_validate(dict(r)) for r in runs]
            if detail.get("path") and self.paths.data_root is not None:
                from src.services.dataset_coverage import compute_dataset_coverage

                detail["coverage"] = compute_dataset_coverage(self.paths.data_root / str(detail["path"]))
            return DatasetDetail.model_validate(detail)

    # ------------------------------------------------------------------------------------------------ US1: đọc
    def _can_train(self) -> bool:
        p = self.paths.train_python
        return bool(p and p.is_file())

    def overview(self) -> Overview:
        with self._connect() as con:
            meta = {r["key"]: r["value"] for r in rows(con, "SELECT * FROM meta")}
            evals = rows(con, "SELECT kind, COUNT(*) n FROM eval_run GROUP BY kind")
            ds_size = con.execute("SELECT COALESCE(SUM(size_bytes),0) s FROM dataset").fetchone()["s"]
            latest = rows(
                con,
                "SELECT * FROM eval_run WHERE started IS NOT NULL ORDER BY started DESC LIMIT 8",
            )
            assigned = rows(con, "SELECT robot_id, slot, ref_id FROM assignment")
        root = str(self.paths.data_root) if self.paths.data_root is not None else None
        return Overview.model_validate(
            {
                "indexed_at": meta.get("indexed_at"),
                "counts": jload(meta.get("counts"), {}),
                "evals_by_kind": evals,
                "dataset_bytes": ds_size,
                "latest_evals": latest,
                "assignments": assigned,
                "root": root,
                "can_train": self._can_train(),
            }
        )

    def list_robots(self, include_hidden: bool = False) -> list[RobotSummary]:
        with self._connect() as con:
            out = [
                _assets(_fix_robot(r))
                for r in rows(
                    con,
                    "SELECT * FROM robot WHERE hidden=0 OR ? ORDER BY hidden, (status='active') DESC, id",
                    (int(include_hidden),),
                )
            ]
            for r in out:
                r.pop("embodiment", None)
                r["in_scope"] = _in_scope(r.get("kind"))
                r["n_datasets"] = con.execute("SELECT COUNT(*) c FROM dataset WHERE robot_id=?", (r["id"],)).fetchone()["c"]
                r["n_models"] = con.execute(
                    "SELECT COUNT(*) c FROM model WHERE robot_id=? AND hidden=0", (r["id"],)
                ).fetchone()["c"]
                r["assignment"] = {
                    a["slot"]: a["ref_id"]
                    for a in rows(con, "SELECT slot, ref_id FROM assignment WHERE robot_id=?", (r["id"],))
                }
                u = one(con, "SELECT updated FROM robot_user WHERE id=?", (r["id"],))
                r["updated"] = u["updated"] if u else None
        return [RobotSummary.model_validate(r) for r in out]

    def get_robot(self, robot_id: str) -> RobotDetail | None:
        with self._connect() as con:
            r = one(con, "SELECT * FROM robot WHERE id=?", (robot_id,))
            if not r:
                return None
            r = _assets(_fix_robot(r))
            r["in_scope"] = _in_scope(r.get("kind"))
            _robot_usage(con, r)
            configured = robot_configured(con, robot_id)
            datasets = [
                _fix_dataset(d) for d in rows(con, "SELECT * FROM dataset WHERE robot_id=? ORDER BY id", (robot_id,))
            ]
            for d in datasets:
                d["compat"] = compat_dataset(con, r, d)
                _with_data_check(d)
                d.pop("stats", None)
            models = [
                _fix_model(m)
                for m in rows(
                    con, "SELECT * FROM model WHERE robot_id=? AND hidden=0 ORDER BY run_id, checkpoint", (robot_id,)
                )
            ]
            from src.services.training_inputs import model_input_metadata

            for m in models:
                m.update(model_input_metadata(self.paths.data_root, m))
                m["compat"] = compat_model(con, r, m)
                _model_usage(con, m)
            tasks = [_task_usage(con, t) for t in rows(con, "SELECT * FROM task WHERE robot_id=?", (robot_id,))]
            assignment = {a["slot"]: a for a in rows(con, "SELECT * FROM assignment WHERE robot_id=?", (robot_id,))}
            history = rows(
                con, "SELECT * FROM assignment_history WHERE robot_id=? ORDER BY id DESC LIMIT 30", (robot_id,)
            )
        return RobotDetail.model_validate(
            {
                "robot": r,
                "configured": configured,
                "datasets": datasets,
                "models": models,
                "tasks": tasks,
                "assignment": assignment,
                "history": history,
            }
        )

    def list_tasks(self) -> list[TaskSummary]:
        with self._connect() as con:
            out = rows(con, "SELECT * FROM task ORDER BY (status='active') DESC, id")
            for t in out:
                for k in ("levels", "splits", "seeds"):
                    t[k] = jload(t[k])
                t["n_datasets"] = con.execute("SELECT COUNT(*) c FROM dataset WHERE task_id=?", (t["id"],)).fetchone()["c"]
                t["n_evals"] = con.execute("SELECT COUNT(*) c FROM eval_run WHERE task_id=?", (t["id"],)).fetchone()["c"]
                kind = one(con, "SELECT kind FROM robot WHERE id=?", (t.get("robot_id"),))
                t["in_scope"] = kind is not None and _in_scope(kind["kind"])
                t["capabilities"] = TASK_CAPABILITIES.get(t["id"], {})
        return [TaskSummary.model_validate(t) for t in out]

    def list_runs(self) -> list[TrainRun]:
        with self._connect() as con:
            out = [_fix_run(r) for r in rows(con, "SELECT * FROM train_run t WHERE NOT EXISTS (SELECT 1 FROM model m WHERE m.run_id=t.id) "
                                                     "OR EXISTS (SELECT 1 FROM model m WHERE m.run_id=t.id AND m.hidden=0) "
                                                     "ORDER BY (finished=1) DESC, id")]
        return [TrainRun.model_validate(r) for r in out]

    def get_run(self, run_id: str) -> RunDetail | None:
        with self._connect() as con:
            r = one(con, "SELECT * FROM train_run WHERE id=?", (run_id,))
            if not r:
                return None
            r = _fix_run(r)
            r["models"] = [
                _model_usage(con, _fix_model(m))
                for m in rows(con, "SELECT * FROM model WHERE run_id=? ORDER BY checkpoint", (run_id,))
            ]
            r["evals"] = rows(con, "SELECT * FROM eval_run WHERE run_id=? ORDER BY kind, level, split", (run_id,))
        rep = phase_report(self.paths.outputs, run_id)  # spec 009: đọc từ đĩa, không thêm cột
        r["phase_sampling"] = {"achieved": rep} if rep else None
        return RunDetail.model_validate(r)

    def list_models(
        self, robot: str | None = None, only_final: bool = False, include_hidden: bool = False
    ) -> list[ModelSummary]:
        sql, args = "SELECT * FROM model WHERE (hidden=0 OR ?)", [int(include_hidden)]
        if robot:
            sql += " AND robot_id=?"
            args.append(robot)
        if only_final:
            sql += " AND status IN ('final','custom')"
        with self._connect() as con:
            out = [_fix_model(m) for m in rows(con, sql + " ORDER BY hidden, run_id, checkpoint, id", args)]
            from src.services.training_inputs import model_input_metadata

            scores = _validation_scores(self.paths.data_root, {m.get("run_id") for m in out})
            for m in out:
                m.update(model_input_metadata(self.paths.data_root, m))
                m["val_loss"] = scores.get((m.get("run_id"), m.get("checkpoint")))
                m["n_evals"] = con.execute("SELECT COUNT(*) c FROM eval_run WHERE model_id=?", (m["id"],)).fetchone()["c"]
                m["assigned_to"] = [
                    u["robot_id"]
                    for u in rows(con, "SELECT robot_id FROM assignment WHERE slot='model' AND ref_id=?", (m["id"],))
                ]
                u = one(con, "SELECT updated FROM model_user WHERE id=?", (m["id"],))
                m["updated"] = u["updated"] if u else None
        return [ModelSummary.model_validate(m) for m in out]

    def get_model(self, model_id: str) -> ModelDetail | None:
        with self._connect() as con:
            m = one(con, "SELECT * FROM model WHERE id=?", (model_id,))
            if not m:
                return None
            from src.services.training_inputs import model_input_metadata

            m = _model_usage(con, _fix_model(m))
            m.update(model_input_metadata(self.paths.data_root, m))
            evals = rows(con, "SELECT * FROM eval_run WHERE model_id=? ORDER BY kind, level, split", (model_id,))
            run = one(con, "SELECT * FROM train_run WHERE id=?", (m["run_id"],)) if m["run_id"] else None
            if run is not None:
                run["checkpoints"] = jload(run.get("checkpoints"), [])  # cột thêm (Khoa); `finished` giữ giá trị thô
            robots_ = rows(con, "SELECT * FROM robot WHERE hidden=0 ORDER BY (status='active') DESC, id")
            fit = [{"id": r["id"], "name": r["name"], "problems": compat_model(con, r, m)} for r in robots_]
            assigned = [
                a["robot_id"]
                for a in rows(con, "SELECT robot_id FROM assignment WHERE slot='model' AND ref_id=?", (model_id,))
            ]
        return ModelDetail.model_validate(
            {"model": m, "evals": evals, "run": run, "robots": fit, "assigned_to": assigned}
        )

    def list_evals(
        self,
        kind: str | None = None,
        model: str | None = None,
        task: str | None = None,
        level: int | None = None,
        split: str | None = None,
    ) -> list[EvalRun]:
        sql, args = "SELECT * FROM eval_run WHERE 1=1 AND (model_id IS NULL OR model_id NOT IN (SELECT id FROM model WHERE hidden=1))", []
        # tên cột lấy từ danh sách cố định, giá trị qua `?` (constitution: SQL tham số)
        for col, val in (("kind", kind), ("model_id", model), ("task_id", task), ("level", level), ("split", split)):
            if val is not None:
                sql += f" AND {col}=?"
                args.append(val)
        with self._connect() as con:
            out = rows(con, sql + " ORDER BY kind, task_id, level, split, tag", args)
        return [EvalRun.model_validate(r) for r in out]

    def compare_evals(self, task: str = "humanoid_pallet", level: int | None = None, kind: str = "eval") -> EvalCompare:
        """Evaluation rows of one task that may be placed side by side. Rows are grouped by the conditions that must
        match for a fair comparison: same seed range, same episode_seconds, same level. The response flags every row
        whose conditions differ from the majority of its level."""
        sql, args = "SELECT * FROM eval_run WHERE task_id=? AND kind=? AND (model_id IS NULL OR model_id NOT IN (SELECT id FROM model WHERE hidden=1))", [task, kind]
        if level is not None:
            sql += " AND level=?"
            args.append(level)
        with self._connect() as con:
            out = rows(con, sql + " ORDER BY level, split, model_id", args)
        groups: dict[tuple, list] = {}
        for r in out:
            key = (r["level"], r["seed_first"], r["seed_last"], r["episode_seconds"])
            groups.setdefault(key, []).append(r["tag"])
        biggest: dict = {}
        for (lvl, a, b, es), tags in groups.items():
            if lvl not in biggest or len(tags) > len(groups[biggest[lvl]]):
                biggest[lvl] = (lvl, a, b, es)
        for r in out:
            key = (r["level"], r["seed_first"], r["seed_last"], r["episode_seconds"])
            r["comparable"] = key == biggest.get(r["level"])
            r["conditions"] = {"seeds": [r["seed_first"], r["seed_last"]], "episode_seconds": r["episode_seconds"]}
        return EvalCompare.model_validate(
            {
                "task": task,
                "kind": kind,
                "rows": out,
                "reference_conditions": {
                    str(k): {"seeds": [v[1], v[2]], "episode_seconds": v[3]} for k, v in biggest.items()
                },
            }
        )

    def list_jobs(self) -> list[JobSummary]:
        with self._connect() as con:
            out = [_fix_job(j) for j in rows(con, "SELECT * FROM job ORDER BY id DESC LIMIT 100")]
        out = [_with_live_steps(j, self.paths.data_root) for j in out]
        for j in out:
            j.update(resume_info(self.paths, j))
            j.pop("command")
        return [JobSummary.model_validate(j) for j in out]

    def get_job(self, job_id: int) -> JobDetail | None:
        with self._connect() as con:
            j = one(con, "SELECT * FROM job WHERE id=?", (job_id,))
        if not j:
            return None
        j.update(resume_info(self.paths, j))
        return JobDetail.model_validate(_with_live_steps(_fix_job(j), self.paths.data_root))

    def estimates(self) -> JobEstimates:
        with self._connect() as con:
            return _estimates(con)

    def design_dirs(self) -> list[DesignDir]:
        """Folders under design/ with the URDF / USD files they contain, to fill the robot form (paths are relative to
        the folder). Không cần DB; thiếu STUDIO_ASSETS_ROOT → StudioUnavailableError."""
        design = self.paths.design
        out = []
        if not design.is_dir():
            return out
        skip = ("meshes", "Textures", "textures", "__pycache__", "tasks", "cad_tools")
        for d in sorted(p for p in design.iterdir() if p.is_dir() and not p.name.startswith(("_", "."))):  # ".incoming": gói robot đang tải lên
            urdf, usd = [], []
            for root, dirs, files in os.walk(d):
                depth = len(Path(root).relative_to(d).parts)
                dirs[:] = [x for x in dirs if x not in skip and depth < 4]
                for f in files:
                    rel = str((Path(root) / f).relative_to(d)).replace("\\", "/")
                    if f.lower().endswith(".urdf"):
                        urdf.append(rel)
                    elif f.lower().endswith(USD_EXT):
                        usd.append(rel)
            out.append(DesignDir(dir=d.name, urdf=sorted(urdf)[:60], usd=sorted(usd)[:60]))
        return out

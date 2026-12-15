"""Training management studio backend. Reads the project files; writes only (a) robot assignments in the studio DB and
(b) the output of train jobs the user starts (outputs/<run>, results/train_<run>.json, logs/studio/job_<id>.log).
Run:  backend\\.venv\\Scripts\\python.exe -m uvicorn app.main:app --port 8700   (from backend\\)"""
import asyncio
import pathlib
import time
from typing import Any

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from . import config as C
from . import dataset_upload, db, devices, episodes, groot, indexer, jobs, manage, model_download, train_configs

app = FastAPI(title="Training Management Studio", version="0.2.0")


@app.on_event("startup")
def _startup():
    db.init()
    with db.session() as con:
        n = con.execute("SELECT COUNT(*) c FROM robot").fetchone()["c"]
    if n == 0:
        indexer.reindex()
    jobs.start()


def _fix_robot(r):
    r["cameras"] = db.jload(r.get("cameras"), [])
    r["embodiment"] = db.jload(r.get("embodiment"))
    return r


def _fix_dataset(d):
    for k in ("cameras", "feature_names", "stats"):
        d[k] = db.jload(d.get(k))
    return d


def _fix_model(m):
    m["cameras"] = db.jload(m.get("cameras"), [])
    return m


def _fix_run(r):
    r["checkpoints"] = db.jload(r.get("checkpoints"), [])
    r["finished"] = None if r.get("finished") is None else bool(r["finished"])
    return r


# ------------------------------------------------------------------------------------------------ compatibility
def compat_dataset(con, robot, ds):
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


def compat_model(con, robot, m):
    problems = []
    if not m["robot_id"]:
        problems.append("model chưa gắn robot nào (bấm Sửa model để chọn robot hoặc dataset)")
    elif m["robot_id"] != robot["id"]:
        problems.append(f"model thuộc robot '{m['robot_id']}', không phải '{robot['id']}'")
    if robot["state_dim"] and m["state_dim"] and robot["state_dim"] != m["state_dim"]:
        problems.append(f"state {m['state_dim']}-D ≠ robot {robot['state_dim']}-D")
    if robot["action_dim"] and m["action_dim"] and robot["action_dim"] != m["action_dim"]:
        problems.append(f"action {m['action_dim']}-D ≠ robot {robot['action_dim']}-D")
    rc = set(db.jload(robot.get("cameras"), []))
    mc = set(db.jload(m.get("cameras"), []))
    if rc and mc and rc != mc:
        problems.append(f"camera model {sorted(mc)} ≠ robot {sorted(rc)}")
    return problems


# ------------------------------------------------------------------------------------------------ read endpoints
@app.get("/api/health")
def health():
    return {"ok": True}


@app.get("/api/overview")
def overview():
    with db.session() as con:
        meta = {r["key"]: r["value"] for r in db.rows(con, "SELECT * FROM meta")}
        evals = db.rows(con, "SELECT kind, COUNT(*) n FROM eval_run GROUP BY kind")
        ds_size = con.execute("SELECT COALESCE(SUM(size_bytes),0) s FROM dataset").fetchone()["s"]
        latest = db.rows(con, "SELECT tag, kind, model_id, level, split, n, k, rate, lo, hi, started FROM eval_run "
                              "WHERE started IS NOT NULL ORDER BY started DESC LIMIT 8")
        assigned = db.rows(con, "SELECT robot_id, slot, ref_id FROM assignment")
        return {"indexed_at": meta.get("indexed_at"), "counts": db.jload(meta.get("counts"), {}),
                "evals_by_kind": evals, "dataset_bytes": ds_size, "latest_evals": latest, "assignments": assigned,
                "root": str(C.ROOT), "can_train": jobs.can_train()}


@app.post("/api/reindex")
def reindex():
    return indexer.reindex()


def _assets(r):
    """The three Isaac Sim assets of a robot. urdf and usd are required; usd_ros (USD with the ROS 2 graph) is optional."""
    a = {"urdf": r.get("urdf"), "usd": r.get("usd"), "usd_ros": r.get("usd_ros")}
    r["assets"] = a
    r["assets_complete"] = bool(a["urdf"] and a["usd"])
    r["missing_assets"] = [k for k in ("urdf", "usd") if not a[k]]
    return r


@app.get("/api/robots")
def robots(include_hidden: bool = False):
    with db.session() as con:
        out = [_assets(_fix_robot(r)) for r in db.rows(
            con, "SELECT * FROM robot WHERE hidden=0 OR ? ORDER BY hidden, (status='active') DESC, id", (int(include_hidden),))]
        for r in out:
            r.pop("embodiment", None)
            r["n_datasets"] = con.execute("SELECT COUNT(*) c FROM dataset WHERE robot_id=?", (r["id"],)).fetchone()["c"]
            r["n_models"] = con.execute("SELECT COUNT(*) c FROM model WHERE robot_id=? AND hidden=0", (r["id"],)).fetchone()["c"]
            r["assignment"] = {a["slot"]: a["ref_id"] for a in db.rows(
                con, "SELECT slot, ref_id FROM assignment WHERE robot_id=?", (r["id"],))}
        return out


class RobotBody(BaseModel):
    id: str | None = None
    name: str | None = None
    kind: str | None = None
    status: str | None = None
    description: str | None = None
    state_dim: int | None = None
    action_dim: int | None = None
    cameras: list[str] | None = None
    design_dir: str | None = None
    urdf: str | None = None
    usd: str | None = None
    usd_ros: str | None = None
    notes: str | None = None


@app.get("/api/design/dirs")
def design_dirs():
    """Folders under design/ with the URDF / USD files they contain, to fill the robot form (paths are relative to the folder)."""
    out = []
    if not C.DESIGN.is_dir():
        return out
    for d in sorted(p for p in C.DESIGN.iterdir() if p.is_dir() and not p.name.startswith("_")):
        urdf, usd = [], []
        for root, dirs, files in __import__("os").walk(d):
            depth = len(pathlib.Path(root).relative_to(d).parts)
            dirs[:] = [x for x in dirs if x not in ("meshes", "Textures", "textures", "__pycache__", "tasks", "cad_tools") and depth < 4]
            for f in files:
                rel = str((pathlib.Path(root) / f).relative_to(d)).replace("\\", "/")
                if f.lower().endswith(".urdf"):
                    urdf.append(rel)
                elif f.lower().endswith(manage.USD_EXT):
                    usd.append(rel)
        out.append({"dir": d.name, "urdf": sorted(urdf)[:60], "usd": sorted(usd)[:60]})
    return out


def _bad(e):
    return HTTPException(409 if isinstance(e, manage.Conflict) else 400, str(e))


@app.post("/api/robots")
def robot_create(body: RobotBody):
    try:
        return {"id": manage.create_robot(body.model_dump())}
    except (manage.Invalid, manage.Conflict) as e:
        raise _bad(e)


@app.put("/api/robots/{rid}")
def robot_update(rid: str, body: RobotBody):
    patch = {k: v for k, v in body.model_dump().items() if k in body.model_fields_set and k != "id"}
    try:
        r = manage.update_robot(rid, patch)
    except (manage.Invalid, manage.Conflict) as e:
        raise _bad(e)
    if r is None:
        raise HTTPException(404, "robot not found")
    return {"id": r}


@app.delete("/api/robots/{rid}")
def robot_delete(rid: str):
    mode = manage.delete_robot(rid)
    if mode is None:
        raise HTTPException(404, "robot not found")
    return {"result": mode, "note": "Chỉ bỏ khỏi studio; file URDF/USD/CAD trong design/ không bị xoá."}


@app.post("/api/robots/{rid}/restore")
def robot_restore(rid: str):
    if manage.restore_robot(rid) is None:
        raise HTTPException(404, "robot không ở trạng thái đã xoá")
    return {"id": rid}


@app.get("/api/robots/{rid}")
def robot_detail(rid: str):
    with db.session() as con:
        r = db.one(con, "SELECT * FROM robot WHERE id=?", (rid,))
        if not r:
            raise HTTPException(404, "robot not found")
        r = _assets(_fix_robot(r))
        configured = manage.robot_configured(con, rid)
        datasets = [_fix_dataset(d) for d in db.rows(con, "SELECT * FROM dataset WHERE robot_id=? ORDER BY id", (rid,))]
        for d in datasets:
            d["compat"] = compat_dataset(con, r, d)
            d.pop("stats", None)
        models = [_fix_model(m) for m in db.rows(con, "SELECT * FROM model WHERE robot_id=? AND hidden=0 ORDER BY run_id, checkpoint", (rid,))]
        for m in models:
            m["compat"] = compat_model(con, r, m)
        tasks = db.rows(con, "SELECT * FROM task WHERE robot_id=?", (rid,))
        assignment = {a["slot"]: a for a in db.rows(con, "SELECT * FROM assignment WHERE robot_id=?", (rid,))}
        history = db.rows(con, "SELECT * FROM assignment_history WHERE robot_id=? ORDER BY id DESC LIMIT 30", (rid,))
        return {"robot": r, "configured": configured, "datasets": datasets, "models": models, "tasks": tasks,
                "assignment": assignment, "history": history}


class AssignBody(BaseModel):
    slot: str          # "dataset" | "model"
    ref_id: str | None  # None = clear
    note: str | None = None


@app.post("/api/robots/{rid}/assign")
def assign(rid: str, body: AssignBody):
    if body.slot not in ("dataset", "model"):
        raise HTTPException(400, "slot phải là 'dataset' hoặc 'model'")
    with db.session() as con:
        r = db.one(con, "SELECT * FROM robot WHERE id=? AND hidden=0", (rid,))
        if not r:
            raise HTTPException(404, "robot not found")
        now = time.strftime("%Y-%m-%dT%H:%M:%S")
        if body.ref_id is None:
            con.execute("DELETE FROM assignment WHERE robot_id=? AND slot=?", (rid, body.slot))
        else:
            if body.slot == "dataset":
                x = db.one(con, "SELECT * FROM dataset WHERE id=?", (body.ref_id,))
                problems = compat_dataset(con, r, x) if x else ["dataset không tồn tại"]
            else:
                x = db.one(con, "SELECT * FROM model WHERE id=?", (body.ref_id,))
                problems = compat_model(con, r, x) if x else ["model không tồn tại"]
            if problems:
                raise HTTPException(409, {"message": "Không tương thích", "problems": problems})
            con.execute("INSERT OR REPLACE INTO assignment VALUES (?,?,?,?,?)", (rid, body.slot, body.ref_id, body.note, now))
        con.execute("INSERT INTO assignment_history (robot_id, slot, ref_id, note, at) VALUES (?,?,?,?,?)",
                    (rid, body.slot, body.ref_id, body.note, now))
    return {"ok": True}


@app.get("/api/tasks")
def tasks():
    with db.session() as con:
        out = db.rows(con, "SELECT * FROM task ORDER BY (status='active') DESC, id")
        for t in out:
            for k in ("levels", "splits", "seeds"):
                t[k] = db.jload(t[k])
            t["n_datasets"] = con.execute("SELECT COUNT(*) c FROM dataset WHERE task_id=?", (t["id"],)).fetchone()["c"]
            t["n_evals"] = con.execute("SELECT COUNT(*) c FROM eval_run WHERE task_id=?", (t["id"],)).fetchone()["c"]
        return out


@app.get("/api/datasets")
def datasets(robot: str | None = None, task: str | None = None, include_old: bool = True):
    sql, args = "SELECT * FROM dataset WHERE 1=1", []
    if robot:
        sql += " AND robot_id=?"
        args.append(robot)
    if task:
        sql += " AND task_id=?"
        args.append(task)
    if not include_old:
        sql += " AND status='ok'"
    with db.session() as con:
        out = [_fix_dataset(d) for d in db.rows(con, sql + " ORDER BY (status='ok') DESC, id", args)]
        for d in out:
            d.pop("feature_names", None)
            d.pop("stats", None)
        return out


@app.get("/api/datasets/{did}")
def dataset_detail(did: str):
    with db.session() as con:
        d = db.one(con, "SELECT * FROM dataset WHERE id=?", (did,))
        if not d:
            raise HTTPException(404, "dataset not found")
        d = _fix_dataset(d)
        d["trained_runs"] = db.rows(con, "SELECT id, model_type, steps, final_loss FROM train_run WHERE dataset_id=?", (did,))
        return d


@app.put("/api/datasets/{did}/upload")
async def dataset_upload_zip(did: str, request: Request, overwrite: bool = False):
    """Stream a LeRobot dataset ZIP directly to disk, validate meta/info.json, extract, and reindex."""
    try:
        did_clean, tmp_zip, dest = dataset_upload.begin_upload(did, overwrite=overwrite)
    except dataset_upload.Invalid as e:
        raise HTTPException(400, str(e))
    except dataset_upload.Conflict as e:
        raise HTTPException(409, str(e))
    try:
        with open(tmp_zip, "wb") as f:
            async for chunk in request.stream():
                f.write(chunk)
        result = await asyncio.to_thread(dataset_upload.finalize_upload, did_clean, tmp_zip, dest, overwrite)
        if result.get("dataset"):
            result["dataset"] = _fix_dataset(result["dataset"])
        return result
    except dataset_upload.Invalid as e:
        raise HTTPException(400, str(e))
    except dataset_upload.Conflict as e:
        raise HTTPException(409, str(e))
    finally:
        tmp_zip.unlink(missing_ok=True)


@app.get("/api/runs")
def runs():
    with db.session() as con:
        return [_fix_run(r) for r in db.rows(con, "SELECT * FROM train_run ORDER BY (finished=1) DESC, id")]


@app.get("/api/runs/{rid}")
def run_detail(rid: str):
    with db.session() as con:
        r = db.one(con, "SELECT * FROM train_run WHERE id=?", (rid,))
        if not r:
            raise HTTPException(404, "run not found")
        r = _fix_run(r)
        r["models"] = [_fix_model(m) for m in db.rows(con, "SELECT * FROM model WHERE run_id=? ORDER BY checkpoint", (rid,))]
        r["evals"] = db.rows(con, "SELECT tag, kind, level, split, n, k, rate, lo, hi, exec_steps, checkpoint FROM eval_run "
                                  "WHERE run_id=? ORDER BY kind, level, split", (rid,))
        return r


@app.get("/api/runs/{rid}/loss")
def run_loss(rid: str):
    return {"run": rid, "points": indexer.loss_curve(rid)}


@app.get("/api/runs/{rid}/metrics")
def run_metrics(rid: str):
    return indexer.metrics_series(run_id=rid)


@app.get("/api/models")
def models(robot: str | None = None, only_final: bool = False, include_hidden: bool = False):
    sql, args = "SELECT * FROM model WHERE (hidden=0 OR ?)", [int(include_hidden)]
    if robot:
        sql += " AND robot_id=?"
        args.append(robot)
    if only_final:
        sql += " AND status IN ('final','custom')"
    with db.session() as con:
        out = [_fix_model(m) for m in db.rows(con, sql + " ORDER BY hidden, run_id, checkpoint, id", args)]
        for m in out:
            m["n_evals"] = con.execute("SELECT COUNT(*) c FROM eval_run WHERE model_id=?", (m["id"],)).fetchone()["c"]
            m["assigned_to"] = [u["robot_id"] for u in db.rows(
                con, "SELECT robot_id FROM assignment WHERE slot='model' AND ref_id=?", (m["id"],))]
        return out


class ModelBody(BaseModel):
    path: str | None = None
    name: str | None = None
    notes: str | None = None
    status: str | None = None
    robot_id: str | None = None
    dataset_id: str | None = None


@app.post("/api/models")
def model_register(body: ModelBody):
    try:
        return {"id": manage.register_model(body.model_dump())}
    except (manage.Invalid, manage.Conflict) as e:
        raise _bad(e)


@app.get("/api/model-detail")
def model_detail(id: str):
    with db.session() as con:
        m = db.one(con, "SELECT * FROM model WHERE id=?", (id,))
        if not m:
            raise HTTPException(404, "model not found")
        m = _fix_model(m)
        evals = db.rows(con, "SELECT tag, kind, task_id, level, split, n, k, rate, lo, hi, exec_steps FROM eval_run WHERE model_id=? "
                             "ORDER BY kind, level, split", (id,))
        run = db.one(con, "SELECT id, model_type, steps, final_loss, finished FROM train_run WHERE id=?", (m["run_id"],)) if m["run_id"] else None
        robots_ = db.rows(con, "SELECT * FROM robot WHERE hidden=0 ORDER BY (status='active') DESC, id")
        fit = [{"id": r["id"], "name": r["name"], "problems": compat_model(con, r, m)} for r in robots_]
        assigned = [a["robot_id"] for a in db.rows(con, "SELECT robot_id FROM assignment WHERE slot='model' AND ref_id=?", (id,))]
        return {"model": m, "evals": evals, "run": run, "robots": fit, "assigned_to": assigned}


@app.put("/api/model-edit")
def model_update(id: str, body: ModelBody):
    patch = {k: v for k, v in body.model_dump().items() if k in body.model_fields_set}
    try:
        r = manage.update_model(id, patch)
    except (manage.Invalid, manage.Conflict) as e:
        raise _bad(e)
    if r is None:
        raise HTTPException(404, "model not found")
    return {"id": r}


@app.delete("/api/model-edit")
def model_delete(id: str):
    mode = manage.delete_model(id)
    if mode is None:
        raise HTTPException(404, "model not found")
    return {"result": mode, "note": "Chỉ bỏ khỏi studio; checkpoint trên đĩa không bị xoá."}


@app.post("/api/model-restore")
def model_restore(id: str):
    if manage.restore_model(id) is None:
        raise HTTPException(404, "model không ở trạng thái đã xoá")
    return {"id": id}


@app.get("/api/model-download")
def model_download_zip(id: str, include_optimizer: bool = False):
    """Stream a trained checkpoint folder as a ZIP64 archive (excludes huge optimizer states by default)."""
    try:
        zip_name, entries = model_download.resolve_model_files(id, include_optimizer=include_optimizer)
    except model_download.NotFound as e:
        raise HTTPException(404, str(e))
    except model_download.Invalid as e:
        raise HTTPException(400, str(e))
    total_bytes = model_download.compute_zip_size(entries)
    headers = {
        "Content-Disposition": f'attachment; filename="{zip_name}"',
        "Content-Length": str(total_bytes),
    }
    return StreamingResponse(model_download.stream_zip(entries), media_type="application/zip", headers=headers)


@app.get("/api/evals")
def evals(kind: str | None = None, model: str | None = None, task: str | None = None, level: int | None = None,
          split: str | None = None):
    sql, args = "SELECT * FROM eval_run WHERE 1=1", []
    for col, val in (("kind", kind), ("model_id", model), ("task_id", task), ("level", level), ("split", split)):
        if val is not None:
            sql += f" AND {col}=?"
            args.append(val)
    with db.session() as con:
        return db.rows(con, sql + " ORDER BY kind, task_id, level, split, tag", args)


@app.get("/api/eval/compare")
def eval_compare(task: str = "humanoid_pallet", level: int | None = None, kind: str = "eval"):
    """Evaluation rows of one task that may be placed side by side. Rows are grouped by the conditions that must match for a
    fair comparison (CLAUDE.md): same seed range, same episode_seconds, same level. Groups with a single condition set are
    comparable; the response flags every row whose conditions differ from the majority of its level."""
    sql, args = "SELECT * FROM eval_run WHERE task_id=? AND kind=?", [task, kind]
    if level is not None:
        sql += " AND level=?"
        args.append(level)
    with db.session() as con:
        rows = db.rows(con, sql + " ORDER BY level, split, model_id", args)
    groups = {}
    for r in rows:
        key = (r["level"], r["seed_first"], r["seed_last"], r["episode_seconds"])
        groups.setdefault(key, []).append(r["tag"])
    biggest = {}
    for (lvl, a, b, es), tags in groups.items():
        if lvl not in biggest or len(tags) > len(groups[biggest[lvl]]):
            biggest[lvl] = (lvl, a, b, es)
    for r in rows:
        key = (r["level"], r["seed_first"], r["seed_last"], r["episode_seconds"])
        r["comparable"] = key == biggest.get(r["level"])
        r["conditions"] = {"seeds": [r["seed_first"], r["seed_last"]], "episode_seconds": r["episode_seconds"]}
    return {"task": task, "kind": kind, "rows": rows,
            "reference_conditions": {str(k): {"seeds": [v[1], v[2]], "episode_seconds": v[3]} for k, v in biggest.items()}}


# ------------------------------------------------------------------------------------------------ episodes / media
@app.get("/api/datasets/{did}/episodes")
def dataset_episodes(did: str, offset: int = Query(0, ge=0), limit: int = Query(50, ge=1, le=200), q: str | None = None):
    r = episodes.list_episodes(did, offset, limit, q)
    if r is None:
        raise HTTPException(404, "dataset not found")
    return r


@app.get("/api/datasets/{did}/episodes/{ep}")
def dataset_episode(did: str, ep: int):
    r = episodes.episode_detail(did, ep)
    if r is None or "error" in r:
        raise HTTPException(404, "episode not found")
    return r


@app.get("/api/datasets/{did}/episodes/{ep}/series")
def dataset_episode_series(did: str, ep: int):
    r = episodes.series(did, ep)
    if r is None:
        raise HTTPException(404, "episode not found")
    return r


@app.get("/api/media/{did}/{camera}/{chunk}/{file}")
def media(did: str, camera: str, chunk: int, file: int):
    p = episodes.video_path(did, camera, chunk, file)
    if p is None:
        raise HTTPException(404, "video not found")
    return FileResponse(p, media_type="video/mp4")  # Starlette serves HTTP Range requests, so the browser can seek


# ------------------------------------------------------------------------------------------------ train configs
@app.get("/api/gpu-live")
def gpu_live(gpu: str | None = None):
    return {"ts": time.strftime("%H:%M:%S"), "gpu": jobs.gpu_info(gpu), "gpus": jobs.gpus_info()}


@app.get("/api/train-configs")
def train_config_list():
    return {
        "configs": train_configs.list_configs(),
        "gpu": jobs.gpu_info(),
        "gpus": jobs.gpus_info(),
        "can_train_lerobot": jobs.can_train(),
        "groot_datasets": groot.prepared_datasets(),
    }


@app.get("/api/train-configs/{cid}")
def train_config_get(cid: str):
    cfg = train_configs.get_config(cid)
    if not cfg:
        raise HTTPException(404, f"không tìm thấy config model '{cid}'")
    return {k: v for k, v in cfg.items() if not k.startswith("_")}


@app.post("/api/train-configs")
async def train_config_upload(request: Request):
    try:
        body = await request.json()
    except Exception as e:
        raise HTTPException(400, f"JSON không hợp lệ: {e}")
    try:
        saved = train_configs.save_config(body)
    except train_configs.InvalidConfig as e:
        raise HTTPException(400, str(e))
    return saved


@app.delete("/api/train-configs/{cid}")
def train_config_delete(cid: str):
    res = train_configs.delete_config(cid)
    if res is None:
        raise HTTPException(404, f"không có config tải lên nào cho '{cid}' để xóa")
    return {"result": res}


# ------------------------------------------------------------------------------------------------ jobs (S3)
class TrainBody(BaseModel):
    dataset_id: str
    model_type: str = "act"
    steps: int | None = None
    batch_size: int | None = None
    run_name: str = ""
    mode_id: str | None = None
    modules: dict[str, bool] | None = None
    params: dict[str, Any] | None = None
    gpu_id: str | None = None


def _fix_job(j):
    j["command"] = db.jload(j.get("command"))
    j["params"] = db.jload(j.get("params"), {})
    j["result"] = db.jload(j.get("result"))
    j["gpu"] = bool(j.get("gpu"))
    j.update(jobs.resume_info(j))
    return j


@app.post("/api/jobs/train/preview")
def preview_train(body: TrainBody):
    try:
        cmd, params, warnings = jobs.build_train(
            body.dataset_id, body.model_type, body.steps, body.batch_size, body.run_name or "preview_run",
            mode_id=body.mode_id, modules=body.modules, extra_params=body.params, gpu_id=body.gpu_id, preview=True,
        )
    except ValueError as e:
        raise HTTPException(400, str(e))
    gpu_prefix = f"CUDA_VISIBLE_DEVICES={params['gpu_id']} " if params.get("gpu_id") else ""
    return {"cmd": cmd, "cmd_str": gpu_prefix + " ".join(map(str, cmd)), "params": params, "warnings": warnings}


class PrepareGrootBody(BaseModel):
    dataset_id: str


class ExportBundleBody(BaseModel):
    model_id: str
    bundle_id: str
    version: str
    robot_id: str = "yellowarm_orca_dual"
    sim_namespace: str = "yellowarm_sim"
    exec_steps: int = 16
    cameras: str | None = None
    dataset_id: str | None = None
    gpu_id: str | None = None
    overwrite: bool = False


@app.post("/api/jobs/export-bundle")
def start_export_bundle(body: ExportBundleBody):
    try:
        cmd, params = jobs.build_export_bundle(
            model_id=body.model_id,
            bundle_id=body.bundle_id,
            version=body.version,
            robot_id=body.robot_id,
            sim_namespace=body.sim_namespace,
            exec_steps=body.exec_steps,
            cameras=body.cameras,
            dataset_id=body.dataset_id,
            gpu_id=body.gpu_id,
            overwrite=body.overwrite,
        )
    except ValueError as e:
        raise HTTPException(400, str(e))
    jname = f"export_{params['bundle_file'][:-4]}"
    with db.session() as con:
        dup = db.one(con, "SELECT id FROM job WHERE type='export_bundle' AND status IN ('queued','running') AND name=?", (jname,))
    if dup:
        raise HTTPException(409, f"Đang có job xuất bundle '{params['bundle_file']}' chờ/chạy (#{dup['id']})")
    return {"id": jobs.submit("export_bundle", jname, cmd, params, gpu=True), "bundle_file": params["bundle_file"]}


@app.post("/api/jobs/prepare-groot")
def start_prepare_groot(body: PrepareGrootBody):
    try:
        cmd, params = jobs.build_prepare_groot(body.dataset_id)
    except ValueError as e:
        raise HTTPException(400, str(e))
    name = f"prepare_groot_{body.dataset_id}"
    with db.session() as con:
        dup = db.one(con, "SELECT id FROM job WHERE type='prepare_groot' AND status IN ('queued','running') AND name=?", (name,))
    if dup:
        raise HTTPException(409, f"đã có job chuẩn bị GR00T cho '{body.dataset_id}' đang chờ/chạy (#{dup['id']})")
    return {"id": jobs.submit("prepare_groot", name, cmd, params, gpu=False)}


@app.post("/api/jobs/train")
def start_train(body: TrainBody):
    try:
        cmd, params = jobs.build_train(
            body.dataset_id, body.model_type, body.steps, body.batch_size, body.run_name,
            mode_id=body.mode_id, modules=body.modules, extra_params=body.params, gpu_id=body.gpu_id,
        )
    except ValueError as e:
        raise HTTPException(400, str(e))
    with db.session() as con:
        dup = db.one(con, "SELECT id FROM job WHERE type='train' AND status IN ('queued','running') AND "
                          "json_extract(params, '$.run')=?", (body.run_name,))
    if dup:
        raise HTTPException(409, f"đã có job train '{body.run_name}' đang chờ/chạy (#{dup['id']})")
    return {"id": jobs.submit("train", body.run_name, cmd, params)}


@app.get("/api/jobs")
def list_jobs():
    with db.session() as con:
        out = [_fix_job(j) for j in db.rows(con, "SELECT * FROM job ORDER BY id DESC LIMIT 100")]
    for j in out:
        j.pop("command")
    return out


@app.get("/api/jobs/{jid}")
def job_detail(jid: int):
    with db.session() as con:
        j = db.one(con, "SELECT * FROM job WHERE id=?", (jid,))
    if not j:
        raise HTTPException(404, "job not found")
    return _fix_job(j)


@app.get("/api/jobs/{jid}/log")
def job_log(jid: int, tail: int = Query(80, ge=1, le=500)):
    return {"lines": jobs.tail_log(jid, tail)}


@app.get("/api/jobs/{jid}/metrics")
def job_metrics_api(jid: int):
    m = jobs.job_metrics(jid)
    if m is None:
        raise HTTPException(404, "job not found")
    return m


class ResumeBody(BaseModel):
    batch_size: int | None = None
    steps: int | None = None


@app.post("/api/jobs/{jid}/resume")
def job_resume(jid: int, body: ResumeBody | None = None):
    try:
        cmd, params = jobs.build_resume(
            jid,
            batch_size=body.batch_size if body else None,
            steps=body.steps if body else None,
        )
    except ValueError as e:
        raise HTTPException(400, str(e))
    run_name = params["run"]
    with db.session() as con:
        dup = db.one(con, "SELECT id FROM job WHERE type='train' AND status IN ('queued','running') AND "
                          "json_extract(params, '$.run')=?", (run_name,))
    if dup:
        raise HTTPException(409, f"đã có job train '{run_name}' đang chờ/chạy (#{dup['id']})")
    return {"id": jobs.submit("train", run_name, cmd, params)}


@app.post("/api/jobs/{jid}/cancel")
def job_cancel(jid: int):
    r = jobs.cancel(jid)
    if r is None:
        raise HTTPException(404, "job not found")
    return {"status": r}


# ------------------------------------------------------------------------------------------------ robot devices
class DeviceBody(BaseModel):
    id: str | None = None
    name: str | None = None
    url: str | None = None
    robot_id: str | None = None
    token: str | None = None   # robot agent VLA_MODEL_TOKEN; never returned by the API
    notes: str | None = None


class DeployBody(BaseModel):
    bundle: str
    display_name: str | None = None
    notes: str | None = None
    enable: bool = True
    force: bool = False


class DeviceModelPatch(BaseModel):
    displayName: str | None = None  # noqa: N815
    notes: str | None = None
    isEnabled: bool | None = None  # noqa: N815


class DeviceCommand(BaseModel):
    profile_id: str   # model key "id@version"
    task: str


def _dev(did):
    d = devices.get_device(did)
    if not d:
        raise HTTPException(404, "device not found")
    return d


def _remote(fn, *a, **kw):
    """Run a call to a robot, mapping its failures to HTTP errors."""
    try:
        return fn(*a, **kw)
    except devices.Invalid as e:
        raise HTTPException(400, str(e))
    except devices.Conflict as e:
        raise HTTPException(409, str(e))
    except devices.Remote as e:
        raise HTTPException(e.status if e.status in (400, 401, 404, 409, 413) else 502, str(e))


@app.get("/api/devices")
def device_list():
    return devices.list_devices()


@app.post("/api/devices")
def device_create(body: DeviceBody):
    try:
        return {"id": devices.create_device(body.model_dump())}
    except devices.Invalid as e:
        raise HTTPException(400, str(e))
    except devices.Conflict as e:
        raise HTTPException(409, str(e))


@app.put("/api/devices/{did}")
def device_update(did: str, body: DeviceBody):
    patch = {k: v for k, v in body.model_dump().items() if k in body.model_fields_set and k != "id"}
    try:
        r = devices.update_device(did, patch)
    except devices.Invalid as e:
        raise HTTPException(400, str(e))
    if r is None:
        raise HTTPException(404, "device not found")
    return {"id": r}


@app.delete("/api/devices/{did}")
def device_delete(did: str):
    if not devices.delete_device(did):
        raise HTTPException(404, "device not found")
    return {"deleted": True}


@app.get("/api/devices/{did}/status")
def device_status(did: str):
    return devices.status(_dev(did))


@app.get("/api/devices/{did}/models")
def device_models(did: str):
    return _remote(devices.call, _dev(did), "GET", "/api/vla/bundles")


@app.post("/api/devices/{did}/models")
def device_deploy(did: str, body: DeployBody):
    """Upload a bundle from STUDIO_BUNDLES_DIR to the robot (can take minutes for large bundles)."""
    return _remote(devices.deploy, _dev(did), body.bundle, body.display_name, body.notes, body.enable, body.force)


@app.put("/api/devices/{did}/models/{mid}")
def device_model_update(did: str, mid: int, body: DeviceModelPatch):
    patch = {k: v for k, v in body.model_dump().items() if k in body.model_fields_set}
    return _remote(devices.call, _dev(did), "PUT", f"/api/vla/bundles/{mid}", patch, 120)


@app.delete("/api/devices/{did}/models/{mid}")
def device_model_delete(did: str, mid: int):
    return _remote(devices.call, _dev(did), "DELETE", f"/api/vla/bundles/{mid}", None, 120)


@app.post("/api/devices/{did}/command")
def device_command(did: str, body: DeviceCommand):
    """Test a deployed model: run an instruction on the robot (blocks until the motion ends)."""
    return _remote(devices.call, _dev(did), "POST", "/api/vla/commands", {"profileId": body.profile_id, "task": body.task}, 780)


@app.post("/api/devices/{did}/stop")
def device_stop(did: str):
    return _remote(devices.call, _dev(did), "POST", "/api/vla/stop")


@app.get("/api/bundles")
def bundle_list():
    return devices.list_bundles()


@app.get("/api/bundles/{name}/download")
def bundle_download(name: str):
    try:
        p = devices._bundle_path(name)
    except devices.Invalid as e:
        raise HTTPException(400, str(e))
    if not p.is_file():
        raise HTTPException(404, "bundle not found")
    return FileResponse(p, media_type="application/zip", filename=p.name)


@app.put("/api/bundles/{name}")
async def bundle_upload(name: str, request: Request):
    """Store a bundle ZIP sent as the raw request body (streamed to disk, validated at the end)."""
    try:
        tmp, dest = devices.begin_bundle(name)
    except devices.Invalid as e:
        raise HTTPException(400, str(e))
    except devices.Conflict as e:
        raise HTTPException(409, str(e))
    try:
        with open(tmp, "wb") as f:
            async for chunk in request.stream():
                f.write(chunk)
        return {"name": devices.finish_bundle(tmp, dest)}
    except devices.Invalid as e:
        raise HTTPException(400, str(e))
    finally:
        tmp.unlink(missing_ok=True)


@app.delete("/api/bundles/{name}")
def bundle_delete(name: str):
    try:
        if not devices.delete_bundle(name):
            raise HTTPException(404, "bundle not found")
    except devices.Invalid as e:
        raise HTTPException(400, str(e))
    return {"deleted": True}


# ------------------------------------------------------------------------------------------------ static frontend
if (C.FRONTEND_DIST / "index.html").exists():
    app.mount("/assets", StaticFiles(directory=C.FRONTEND_DIST / "assets"), name="assets")

    @app.get("/{path:path}")
    def spa(path: str):
        if path == "api" or path.startswith("api/"):
            raise HTTPException(404, f"API endpoint not found: /{path}")
        f = C.FRONTEND_DIST / path
        if path and f.is_file():
            return FileResponse(f)
        return FileResponse(C.FRONTEND_DIST / "index.html")

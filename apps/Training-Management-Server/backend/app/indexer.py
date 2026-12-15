"""Scan the project on disk and rebuild the index tables. Read-only with respect to the project: nothing under
datasets/, outputs/, results/ or design/ is ever modified. Success rates etc. are copied from results/*.json as written by
eval_harness.py; they are never recomputed (Wilson is only re-derived to flag mismatches)."""
import ast
import json
import math
import os
import re
import time
from pathlib import Path

import yaml

from . import config as C
from . import db
from .registry import ROBOT_TYPE_TO_ROBOT, ROBOTS, SIM_TO_TASK, TASKS, task_for_dataset

CKPT_RE = re.compile(r"outputs[\\/]+([^\\/]+)[\\/]+checkpoints[\\/]+([^\\/]+)[\\/]", re.I)


def wilson(k, n, z=1.96):
    if not n:
        return (None, None)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (c - h, c + h)


def dir_size(path: Path, pattern="*"):
    total = 0
    for root, _, files in os.walk(path):
        for f in files:
            try:
                total += os.path.getsize(os.path.join(root, f))
            except OSError:
                pass
    return total


def read_json(path: Path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def exists_rel(base: Path, rel):
    return bool(rel) and (base / rel).exists()


# ----------------------------------------------------------------------------------------------- robots / tasks
ROBOT_FIELDS = ("name", "kind", "status", "description", "state_dim", "action_dim", "cameras", "design_dir", "urdf", "usd", "usd_ros", "notes")


def _insert_robot(con, rid, m, source, hidden):
    d = C.DESIGN / m["design_dir"] if m.get("design_dir") else None
    urdf = m.get("urdf") if d and exists_rel(d, m.get("urdf")) else None
    usd = m.get("usd") if d and exists_rel(d, m.get("usd")) else None
    usd_ros = m.get("usd_ros") if d and exists_rel(d, m.get("usd_ros")) else None
    emb = None
    if d:
        for name in ("embodiment.yaml", "robot.yaml"):
            p = d / name
            if p.exists():
                try:
                    emb = yaml.safe_load(p.read_text(encoding="utf-8"))
                except yaml.YAMLError:
                    emb = None
                break
    if rid == "humanoid_yellowarm":
        emb = read_json(C.HUMANOID_JSON)

    def rel(p):
        # asset paths stay relative to <design>/<design_dir>/
        return Path(p).as_posix()

    con.execute(
        "INSERT OR REPLACE INTO robot VALUES (" + ",".join("?" * 16) + ")",
        (rid, m["name"], m.get("kind") or "other", m.get("status") or "design", m.get("description"), m.get("state_dim"),
         m.get("action_dim"), db.jdump(m.get("cameras") or []),
         (m["design_dir"] if d and d.exists() else None),
         rel(urdf) if urdf else None, rel(usd) if usd else None, db.jdump(emb) if emb else None, m.get("notes"),
         source, int(hidden), rel(usd_ros) if usd_ros else None))


def index_robots(con):
    user = {r["id"]: r for r in db.rows(con, "SELECT * FROM robot_user")}
    for rid, m in ROBOTS.items():
        u = user.get(rid)
        merged = {**m, **(db.jload(u["data"], {}) if u else {})}
        _insert_robot(con, rid, merged, "registry+user" if u and u["data"] else "registry", bool(u and u["hidden"]))
    for rid, u in user.items():  # robots created by the user
        if u["custom"]:
            _insert_robot(con, rid, db.jload(u["data"], {}), "user", bool(u["hidden"]))


def index_tasks(con):
    for tid, t in TASKS.items():
        con.execute("INSERT OR REPLACE INTO task VALUES (?,?,?,?,?,?,?,?,?)",
                    (tid, t["name"], t["robot_id"], t["status"], t["description"], db.jdump(t["levels"]),
                     db.jdump(t["splits"]), db.jdump(t["seeds"]), t["sim_script"]))


# ----------------------------------------------------------------------------------------------- datasets
def index_datasets(con):
    stats = (read_json(C.RESULTS / "dataset_stats.json") or {}).get("sets", {})
    if not C.DATASETS.exists():
        return
    known_robots = {r["id"] for r in db.rows(con, "SELECT id FROM robot")}
    for d in sorted(p for p in C.DATASETS.iterdir() if p.is_dir() and not p.name.startswith(".")):
        info = read_json(d / "meta" / "info.json")
        if not info:
            continue
        feats = info.get("features", {})
        st = feats.get("observation.state", {})
        ac = feats.get("action", {})
        cams = [k.split(".")[-1] for k in feats if k.startswith("observation.images.")]
        rtype = info.get("robot_type")
        robot_id = ROBOT_TYPE_TO_ROBOT.get(rtype) or (rtype if rtype in known_robots else None)
        status, note = "ok", None
        if d.name.endswith("_dropframes"):
            status, note = "superseded", "Bản cũ: bộ encode video streaming làm rơi frame (ảnh lệch 1–2 frame); đã có bản sửa."
        task_id = task_for_dataset(d.name)
        if task_id and TASKS[task_id]["status"] == "deprecated" and status == "ok":
            status = "deprecated"
        key = d.name.replace("yellowarm_pallet_", "")
        dstat = stats.get(key) if d.name.startswith("yellowarm_pallet_") and not d.name.endswith("_dropframes") else None
        n_vid = sum(1 for _ in (d / "videos").rglob("*.mp4")) if (d / "videos").exists() else 0
        con.execute(
            "INSERT OR REPLACE INTO dataset VALUES (" + ",".join("?" * 18) + ")",
            (d.name, C.rel(d), robot_id, task_id, rtype, status, note,
             info.get("total_episodes"), info.get("total_frames"), info.get("fps"), info.get("total_tasks"),
             (st.get("shape") or [None])[0], (ac.get("shape") or [None])[0], db.jdump(cams),
             db.jdump({"state": st.get("names"), "action": ac.get("names")}), dir_size(d), n_vid,
             db.jdump(dstat) if dstat else None))


# ----------------------------------------------------------------------------------------------- train runs / models
def _num(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def checkpoint_paths(run):
    if not run:
        return {}
    models = {p.name: p / "pretrained_model" for p in run.glob("checkpoints/*") if p.is_dir() and p.name.isdigit()}
    for p in run.glob("checkpoint-*"):
        step = p.name.removeprefix("checkpoint-")
        if step.isdigit() and (p / "config.json").is_file():
            models[step] = p
    return dict(sorted(models.items(), key=lambda item: int(item[0])))


def native_train_losses(checkpoint):
    state = read_json(checkpoint / "trainer_state.json") or {}
    return [(row["step"], row["loss"]) for row in state.get("log_history", [])
            if "step" in row and "loss" in row]


def _native_groot_dims(pm: Path, c: dict) -> tuple[str | None, int | None, int | None, list[str], int | None]:
    """Extract (model_type, state_dim, action_dim, cameras, chunk_size) from native NVIDIA Isaac-GR00T checkpoint-<step>."""
    is_native = c.get("model_type") == "gr00t_n1d7" or (pm / "processor_config.json").is_file()
    if not is_native:
        return None, None, None, [], None
    sd = ad = None
    stats = read_json(pm / "statistics.json") or {}
    emb_stats = stats.get("new_embodiment") or (next(iter(stats.values())) if stats else {})
    if isinstance(emb_stats, dict):
        st_grp = next(iter((emb_stats.get("state") or {}).values()), {})
        ac_grp = next(iter((emb_stats.get("action") or {}).values()), {})
        if isinstance(st_grp, dict) and isinstance(st_grp.get("min"), list):
            sd = len(st_grp["min"])
        if isinstance(ac_grp, dict) and isinstance(ac_grp.get("min"), list):
            ad = len(ac_grp["min"])
    cams: list[str] = []
    pcfg = read_json(pm / "processor_config.json") or {}
    mcfg = ((pcfg.get("processor_kwargs") or {}).get("modality_configs") or {}).get("new_embodiment") or {}
    vkeys = (mcfg.get("video") or {}).get("modality_keys") or []
    if len(vkeys) == 1 and vkeys[0] == "head":
        cams = ["camera1"]
    elif vkeys:
        cams = list(vkeys)
    return "groot", sd, ad, cams, c.get("action_horizon")


def index_train_and_models(con):
    jsons = {}
    for p in C.RESULTS.glob("train_*.json"):
        j = read_json(p)
        if isinstance(j, dict) and j.get("run"):
            jsons[j["run"]] = (p, j)
    runs = {}
    if C.OUTPUTS.exists():
        for d in sorted(p for p in C.OUTPUTS.iterdir() if p.is_dir()):
            runs[d.name] = d
    for name in sorted(set(runs) | set(jsons)):
        d = runs.get(name)
        pj = jsons.get(name)
        j = pj[1] if pj else {}
        paths = checkpoint_paths(d)
        ckpts = list(paths)
        last = ckpts[-1] if ckpts else None
        # config of the last checkpoint: model type, dataset, steps
        cfg = read_json(paths[last] / "config.json") if d and last else None
        tcfg = read_json(paths[last] / "train_config.json") if d and last else None
        ng_type, _, _, _, _ = _native_groot_dims(paths[last], cfg or {}) if d and last else (None, None, None, [], None)
        mtype = j.get("model") or (cfg or {}).get("type") or ng_type
        ds = None
        if j.get("dataset"):
            ds = Path(str(j["dataset"]).replace("\\", "/")).name
        elif tcfg:
            ds = ((tcfg.get("dataset") or {}).get("repo_id") or "").split("/")[-1] or None
        steps = j.get("steps") or (tcfg or {}).get("steps")
        bs = j.get("batch_size") or (tcfg or {}).get("batch_size")
        con.execute("INSERT OR REPLACE INTO train_run VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    (name, mtype, ds, j.get("init"), steps, bs, int(bool(j.get("finished"))) if j else None,
                     j.get("wall_hours"), j.get("peak_mem_gb_logged"), j.get("final_loss_mean_last5_logs"),
                     j.get("loss_first_log"), db.jdump(ckpts), last, j.get("command"), j.get("log"),
                     C.rel(pj[0]) if pj else None))
        # one model entry per numeric checkpoint
        for step in ckpts:
            pm = paths[step]
            c = read_json(pm / "config.json") or {}
            inp, outp = c.get("input_features", {}), c.get("output_features", {})
            sd = ((inp.get("observation.state") or {}).get("shape") or [None])[0]
            ad = ((outp.get("action") or {}).get("shape") or [None])[0]
            cams = [k.split(".")[-1] for k in inp if k.startswith("observation.images.")]
            ng_t, ng_sd, ng_ad, ng_cams, ng_chunk = _native_groot_dims(pm, c)
            sd = sd or ng_sd
            ad = ad or ng_ad
            cams = cams or ng_cams
            chunk = c.get("chunk_size") or ng_chunk
            dsr = con.execute("SELECT robot_id FROM dataset WHERE id=?", (ds,)).fetchone() if ds else None
            sf_size = sum(f.stat().st_size for f in pm.glob("model*.safetensors") if f.is_file()) or None
            con.execute("INSERT OR REPLACE INTO model VALUES (" + ",".join("?" * 18) + ")",
                        (f"{name}/{step}", name, step, c.get("type") or ng_t or mtype, ds, dsr["robot_id"] if dsr else None,
                         C.rel(pm), sd, ad, db.jdump(cams), chunk,
                         c.get("n_action_steps"), "final" if step == last else "intermediate",
                         sf_size, None, None, "disk", 0))



MODEL_EDIT = ("name", "notes", "status", "robot_id", "dataset_id")


def read_model_dir(path: Path):
    """Describe a pretrained_model directory from its config.json (type, dims, cameras, chunk)."""
    c = read_json(path / "config.json")
    if not isinstance(c, dict):
        return None
    inp, outp = c.get("input_features", {}), c.get("output_features", {})
    sf_size = sum(f.stat().st_size for f in path.glob("model*.safetensors") if f.is_file()) or None
    return {"model_type": c.get("type"), "state_dim": ((inp.get("observation.state") or {}).get("shape") or [None])[0],
            "action_dim": ((outp.get("action") or {}).get("shape") or [None])[0],
            "cameras": [k.split(".")[-1] for k in inp if k.startswith("observation.images.")],
            "chunk_size": c.get("chunk_size"), "n_action_steps": c.get("n_action_steps"),
            "size_bytes": sf_size}


def apply_model_user_layer(con):
    for u in db.rows(con, "SELECT * FROM model_user"):
        data = db.jload(u["data"], {})
        if u["custom"]:
            info = read_model_dir(C.ROOT / data["path"]) if data.get("path") else None
            if not info:
                continue  # the folder disappeared; keep the entry in model_user so it comes back when the folder does
            dsr = con.execute("SELECT robot_id FROM dataset WHERE id=?", (data.get("dataset_id"),)).fetchone() if data.get("dataset_id") else None
            con.execute("INSERT OR REPLACE INTO model VALUES (" + ",".join("?" * 18) + ")",
                        (u["id"], None, None, info["model_type"], data.get("dataset_id"),
                         data.get("robot_id") or (dsr["robot_id"] if dsr else None), data["path"], info["state_dim"],
                         info["action_dim"], db.jdump(info["cameras"]), info["chunk_size"], info["n_action_steps"],
                         data.get("status") or "custom", info["size_bytes"], data.get("name"), data.get("notes"), "user",
                         int(bool(u["hidden"]))))
        else:
            sets = {k: data[k] for k in MODEL_EDIT if k in data}
            sets["hidden"] = int(bool(u["hidden"]))
            con.execute("UPDATE model SET " + ",".join(f"{k}=?" for k in sets) + " WHERE id=?", (*sets.values(), u["id"]))
            if data:
                con.execute("UPDATE model SET source='disk+user' WHERE id=?", (u["id"],))


def _parse_num_token(raw: str) -> float | None:
    m = re.match(r"^([0-9.eE+-]+)([KM]?)$", raw.strip())
    if not m:
        return None
    mult = {"": 1.0, "K": 1000.0, "M": 1_000_000.0}[m.group(2)]
    return float(m.group(1)) * mult


def _parse_log_metrics(path: Path, logging_steps: int = 10) -> dict[int, dict]:
    """Parse multi-metric rows from LeRobot, HuggingFace/Isaac-GR00T, Xiaomi, and ACT log files."""
    if not path.is_file():
        return {}
    text = path.read_bytes()[-2_000_000:].decode("utf-8", errors="replace").replace("\r", "\n")
    by_step: dict[int, dict] = {}

    # 1) LeRobot format: step:1K smpl:8K ep:25 epch:0.13 loss:0.123 grdn:1.45 lr:1.0e-04 ... mem_gb:11.2
    lr_pat = re.compile(r"step:(\S+)\s+smpl:(\S+)\s+ep:(\S+)\s+epch:(\S+)\s+loss:([0-9.eE+-]+)(.*)")
    kv_pat = re.compile(r"\b(grdn|lr|mem_gb):([0-9.eE+-]+)")
    for ln in text.splitlines():
        m = lr_pat.search(ln)
        if m:
            st = _parse_num_token(m.group(1))
            if st is None:
                continue
            step = int(round(st))
            row = by_step.setdefault(step, {"step": step})
            row["loss"] = float(m.group(5))
            ep = _parse_num_token(m.group(3))
            if ep is not None:
                row["episode"] = round(ep, 2)
            epch = _parse_num_token(m.group(4))
            if epch is not None:
                row["epoch"] = round(epch, 4)
            for km in kv_pat.finditer(m.group(6)):
                k, val = km.group(1), float(km.group(2))
                if k == "grdn":
                    row["grad_norm"] = val
                elif k == "lr":
                    row["lr"] = val
                elif k == "mem_gb":
                    row["mem_gb"] = val

    # 2) HuggingFace Trainer / Isaac-GR00T / Xiaomi stdout dicts + tqdm step tracker
    tqdm_pat = re.compile(r"(?:^|\s|\|)\s*(\d+)/(\d+)\s*\[")
    step_hint_pat = re.compile(r"Step\s+(\d+)\s+[—-]")
    dict_pat = re.compile(r"\{[^{}\n]*'(?:loss|train_accuracy|eval_loss|eval_accuracy|learning_rate)'[^{}\n]*\}")
    cur_step = 0
    hf_idx = 0
    for ln in text.splitlines():
        sm = step_hint_pat.search(ln)
        if sm:
            cur_step = int(sm.group(1))
        tm = tqdm_pat.search(ln)
        if tm:
            cand, total = int(tm.group(1)), int(tm.group(2))
            if total >= 5 and cand <= total:
                cur_step = cand
        for dm in dict_pat.finditer(ln):
            try:
                d = ast.literal_eval(dm.group(0))
            except Exception:
                continue
            if not isinstance(d, dict):
                continue
            if "loss" in d and "train_accuracy" not in d:
                hf_idx += 1
            step = int(d.get("step") or cur_step or (hf_idx * logging_steps))
            if step <= 0:
                step = max(1, hf_idx * logging_steps)
            row = by_step.setdefault(step, {"step": step})
            if "loss" in d and d["loss"] is not None:
                row["loss"] = float(d["loss"])
            if "grad_norm" in d and d["grad_norm"] is not None:
                gn = float(d["grad_norm"])
                if math.isfinite(gn):
                    row["grad_norm"] = gn
            if "learning_rate" in d and d["learning_rate"] is not None:
                row["lr"] = float(d["learning_rate"])
            if "train_accuracy" in d and d["train_accuracy"] is not None:
                row["accuracy"] = round(float(d["train_accuracy"]) * 100.0, 2)
            if "eval_accuracy" in d and d["eval_accuracy"] is not None:
                row["eval_accuracy"] = round(float(d["eval_accuracy"]) * 100.0, 2)
            if "epoch" in d and d["epoch"] is not None:
                row["epoch"] = round(float(d["epoch"]), 4)

    # 3) Stanford ACT format: Epoch 120 ... Train loss: 0.082
    act_ep_pat = re.compile(r"\bEpoch\s+(\d+)\b", re.I)
    act_loss_pat = re.compile(r"\b(?:train[_\s]+)?loss\s*[:=]\s*([0-9.eE+-]+)", re.I)
    cur_ep = None
    if not by_step:
        for ln in text.splitlines():
            em = act_ep_pat.search(ln)
            if em:
                cur_ep = int(em.group(1))
            lm = act_loss_pat.search(ln)
            if lm and cur_ep is not None:
                row = by_step.setdefault(cur_ep, {"step": cur_ep, "epoch": float(cur_ep)})
                row["loss"] = float(lm.group(1))

    return by_step


def metrics_series(run_id: str | None = None, log_path: Path | None = None, dataset_id: str | None = None,
                   eff_batch: int | None = None, max_steps: int | None = None, max_points: int = 400) -> dict:
    """Build rich training chart series (step, episode, epoch, loss, loss_ema, accuracy, convergence, grad_norm, lr, mem_gb)
    plus checkpoint sim-eval accuracy points."""
    by_step: dict[int, dict] = {}
    files: list[Path] = []
    if log_path and Path(log_path).is_file():
        files.append(Path(log_path))
    if run_id:
        for p in sorted(C.LOGS.glob(f"train_{run_id}*.log")):
            if not p.name.startswith(f"train_{run_id}_try") and p not in files:
                files.append(p)
        j = read_json(C.RESULTS / f"train_{run_id}.json")
        if j:
            if not dataset_id and j.get("dataset"):
                dataset_id = Path(str(j["dataset"]).replace("\\", "/")).name
            if not eff_batch and j.get("batch_size"):
                eff_batch = int(j["batch_size"])
            if not max_steps and j.get("steps"):
                max_steps = int(j["steps"])
            if j.get("log") and (C.ROOT / j["log"]).is_file() and (C.ROOT / j["log"]) not in files:
                files.append(C.ROOT / j["log"])

    for f in files:
        for s, r in _parse_log_metrics(f).items():
            by_step.setdefault(s, {"step": s}).update(r)

    # Merge exact trainer_state.json from checkpoints if present
    if run_id:
        paths = checkpoint_paths(C.OUTPUTS / run_id)
        if paths:
            last = next(reversed(paths.values()))
            ts = read_json(last / "trainer_state.json") or {}
            for entry in ts.get("log_history", []):
                if "step" not in entry:
                    continue
                s = int(entry["step"])
                row = by_step.setdefault(s, {"step": s})
                if "loss" in entry and entry["loss"] is not None:
                    row["loss"] = float(entry["loss"])
                if "grad_norm" in entry and entry["grad_norm"] is not None and math.isfinite(float(entry["grad_norm"])):
                    row["grad_norm"] = float(entry["grad_norm"])
                if "learning_rate" in entry and entry["learning_rate"] is not None:
                    row["lr"] = float(entry["learning_rate"])
                if "train_accuracy" in entry and entry["train_accuracy"] is not None:
                    row["accuracy"] = round(float(entry["train_accuracy"]) * 100.0, 2)
                if "epoch" in entry and entry["epoch"] is not None:
                    row["epoch"] = round(float(entry["epoch"]), 4)

    # Dataset episode / frame geometry for mapping step -> episode & epoch
    total_episodes, total_frames = None, None
    eval_points = []
    with db.session() as con:
        if not dataset_id and run_id:
            tr = db.one(con, "SELECT dataset_id, batch_size, steps FROM train_run WHERE id=?", (run_id,))
            if tr:
                dataset_id = dataset_id or tr["dataset_id"]
                eff_batch = eff_batch or tr["batch_size"]
                max_steps = max_steps or tr["steps"]
        if dataset_id:
            ds = db.one(con, "SELECT episodes, frames FROM dataset WHERE id=?", (dataset_id,))
            if ds:
                total_episodes, total_frames = ds["episodes"], ds["frames"]
        if run_id:
            evals = db.rows(
                con,
                "SELECT tag, kind, level, split, checkpoint, n, k, rate, lo, hi FROM eval_run "
                "WHERE run_id=? AND rate IS NOT NULL ORDER BY CAST(checkpoint AS INTEGER), tag",
                (run_id,),
            )
            for ev in evals:
                ck_step = int(ev["checkpoint"]) if str(ev.get("checkpoint") or "").isdigit() else None
                eval_points.append({
                    "step": ck_step,
                    "tag": ev["tag"],
                    "kind": ev["kind"],
                    "split": f"L{ev['level']}·{ev['split']}" if ev.get("level") else (ev.get("split") or ev["kind"]),
                    "eval_acc": round(float(ev["rate"]) * 100.0, 1),
                    "lo": round(float(ev["lo"]) * 100.0, 1) if ev.get("lo") is not None else None,
                    "hi": round(float(ev["hi"]) * 100.0, 1) if ev.get("hi") is not None else None,
                    "n": ev["n"],
                    "k": ev["k"],
                })

    eb = max(1, int(eff_batch or 8))
    frames_per_ep = (total_frames / total_episodes) if (total_episodes and total_frames) else 300.0

    ordered = [by_step[k] for k in sorted(by_step)]
    # Compute EMA & convergence score + fill episode/epoch when missing
    ema = None
    first_loss = next((r["loss"] for r in ordered if r.get("loss") is not None and r["loss"] > 0), None)
    for r in ordered:
        s = r["step"]
        if "episode" not in r:
            r["episode"] = round((s * eb) / max(1.0, frames_per_ep), 2)
        if "epoch" not in r and total_frames:
            r["epoch"] = round((s * eb) / max(1, total_frames), 4)
        if r.get("loss") is not None:
            lv = r["loss"]
            ema = lv if ema is None else (0.8 * ema + 0.2 * lv)
            r["loss_ema"] = round(ema, 5)
            r["loss"] = round(lv, 5)
            if first_loss:
                r["convergence"] = round(max(0.0, min(100.0, (1.0 - lv / first_loss) * 100.0)), 2)

    for ep in eval_points:
        if ep["step"] is not None:
            ep["episode"] = round((ep["step"] * eb) / max(1.0, frames_per_ep), 2)

    if len(ordered) > max_points:
        stride = len(ordered) / max_points
        ordered = [ordered[int(i * stride)] for i in range(max_points)] + [ordered[-1]]

    losses = [r["loss"] for r in ordered if r.get("loss") is not None]
    accs = [r["accuracy"] for r in ordered if r.get("accuracy") is not None]
    check = None
    if run_id:
        try:  # written by scripts/groot_policy_check.py when a native GR00T run ends
            check = json.loads((C.OUTPUTS / run_id / "studio_policy_check.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            pass
    return {
        "policy_check": check,
        "run": run_id,
        "dataset": dataset_id,
        "total_episodes": total_episodes,
        "total_frames": total_frames,
        "effective_batch": eb,
        "max_steps": max_steps,
        "points": ordered,
        "eval_points": eval_points,
        "summary": {
            "current_step": ordered[-1]["step"] if ordered else 0,
            "current_episode": ordered[-1].get("episode", 0) if ordered else 0,
            "current_epoch": ordered[-1].get("epoch") if ordered else None,
            "first_loss": losses[0] if losses else None,
            "last_loss": losses[-1] if losses else None,
            "min_loss": min(losses) if losses else None,
            "last_accuracy": accs[-1] if accs else None,
            "best_eval_acc": max((e["eval_acc"] for e in eval_points), default=None),
        },
    }


def loss_curve(run_id: str, max_points=400):
    """Backward-compatible [[step, loss], ...] wrapper around metrics_series."""
    ms = metrics_series(run_id=run_id, max_points=max_points)
    return [[r["step"], r["loss"]] for r in ms["points"] if r.get("loss") is not None]


# ----------------------------------------------------------------------------------------------- eval runs
def _kind(tag: str):
    t = tag.lower()
    for prefix, kind in (("val_", "validation"), ("demo_", "demo"), ("expert_", "expert")):
        if t.startswith(prefix):
            return kind
    if any(w in t for w in ("smoke", "verify", "test_", "reorg", "recheck")):
        return "smoke"
    return "eval"


def _args(extra, flag):
    extra = extra or []
    for i, a in enumerate(extra):
        if a == flag and i + 1 < len(extra):
            return extra[i + 1]
    return None


def index_evals(con):
    for p in sorted(C.RESULTS.glob("*.json")):
        s = p.read_text(encoding="utf-8", errors="replace")
        try:
            r = json.loads(s)
        except ValueError:
            r = None
        if isinstance(r, dict) and "n_episodes" in r and "wilson95" in r:
            cfg = r.get("config", {})
            m = CKPT_RE.search(str(cfg.get("checkpoint", "")) + "\\")
            run, step = (m.group(1), m.group(2)) if m else (None, None)
            if run and step == "last":
                row = con.execute("SELECT last_checkpoint FROM train_run WHERE id=?", (run,)).fetchone()
                step = row["last_checkpoint"] if row and row["last_checkpoint"] else step
            extra = cfg.get("extra_sim_args") or []
            lvl = _args(extra, "--level")
            split = _args(extra, "--split")
            task = SIM_TO_TASK.get(Path(str(cfg.get("sim_script", "yellowarm_sim.py")).replace("\\", "/")).name,
                                   "cube_in_box" if not cfg.get("sim_script") else None)
            lo, hi = r["wilson95"]
            elo, ehi = wilson(r.get("n_success"), r["n_episodes"])
            ok = int(elo is not None and abs(elo - lo) < 2e-3 and abs(ehi - hi) < 2e-3)
            seeds = cfg.get("seeds") or [cfg.get("seed"), None]
            con.execute("INSERT OR REPLACE INTO eval_run VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                        (r.get("tag") or p.stem, _kind(p.stem), f"{run}/{step}" if run else None, run, step, task,
                         int(lvl) if lvl else None, split, r["n_episodes"], r.get("n_success"), r.get("success_rate"), lo, hi,
                         int(bool(r.get("complete"))), cfg.get("exec_steps"), cfg.get("episode_seconds"), seeds[0],
                         seeds[1] if len(seeds) > 1 else None, int("--smooth" in extra), r.get("infer_ms_mean"),
                         r.get("infer_ms_max"), r.get("vram_peak_gib"), r.get("wall_seconds"), r.get("started"),
                         (r.get("server_info") or {}).get("policy_type"), p.name, ok))
            continue
        # expert files: JSON lines, one object per try ({"try","seed","success",...})
        lines = [ln for ln in s.splitlines() if ln.strip().startswith("{")]
        try:
            recs = [json.loads(ln) for ln in lines]
        except ValueError:
            continue
        if recs and all(isinstance(x, dict) and "success" in x and "seed" in x for x in recs):
            k = sum(1 for x in recs if x["success"])
            n = len(recs)
            lo, hi = wilson(k, n)
            seeds = [x["seed"] for x in recs]
            con.execute("INSERT OR REPLACE INTO eval_run VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                        (p.stem, "expert", None, None, None, "humanoid_pallet", recs[0].get("level"), recs[0].get("split"),
                         n, k, k / n, lo, hi, 1, None, None, min(seeds), max(seeds), 0, None, None, None, None, None,
                         "expert", p.name, None))


# ----------------------------------------------------------------------------------------------- entry
def reindex():
    t0 = time.time()
    with db.session() as con:
        for t in db.INDEX_TABLES:
            con.execute(f"DELETE FROM {t}")
        index_robots(con)
        index_tasks(con)
        index_datasets(con)
        index_train_and_models(con)
        index_evals(con)
        apply_model_user_layer(con)
        counts = {t: con.execute(f"SELECT COUNT(*) c FROM {t}" + (" WHERE hidden=0" if t in ("robot", "model") else "")).fetchone()["c"]
                  for t in ("robot", "task", "dataset", "train_run", "model", "eval_run")}
        con.execute("INSERT OR REPLACE INTO meta VALUES ('indexed_at', ?)", (time.strftime("%Y-%m-%dT%H:%M:%S"),))
        con.execute("INSERT OR REPLACE INTO meta VALUES ('counts', ?)", (db.jdump(counts),))
    return {"seconds": round(time.time() - t0, 2), "counts": counts}

"""Lập chỉ mục thư mục dữ liệu của Training app (ADR-012, spec 001).

Chép từ `apps/Training-Management-Server/backend/app/indexer.py` (bản cũ giữ nguyên để đối chiếu). Chỉ đọc thư mục
dữ liệu; không sửa gì dưới datasets/, outputs/, results/, design/ (spec FR-005). Số liệu (success rate…) chép từ
results/*.json, không tính lại; Wilson chỉ tính để gắn cờ lệch (FR-004).

Khác bản cũ chỉ ở nguồn đường dẫn: `C.ROOT` → `STUDIO_DATA_ROOT`, `C.REPO` → `STUDIO_ASSETS_ROOT`,
`C.DESIGN` → `<STUDIO_ASSETS_ROOT>/design`; ghi vào DB riêng (`StudioPaths.session()`, không tạo DB — FR-016).
"""

from __future__ import annotations

import json
import math
import os
import re
import sqlite3
import time
from pathlib import Path

import yaml

from src.models.training import LossCurve, ReindexResult
from src.services.dataset_origin import read_origin
from src.services.studio_db import INDEX_TABLES, StudioPaths, jdump, jload, rows
from src.services.studio_registry import ROBOT_TYPE_TO_ROBOT, ROBOTS, SIM_TO_TASK, TASKS, task_for_dataset
from src.services.task_store import load_user_tasks

CKPT_RE = re.compile(r"outputs[\\/]+([^\\/]+)[\\/]+checkpoints[\\/]+([^\\/]+)[\\/]", re.I)
LOSS_RE = re.compile(rb"step:(\d+(?:\.\d+)?)([KM]?)\s+smpl:\S+\s+ep:\S+\s+epch:\S+\s+loss:([0-9.eE+-]+)")
ROBOT_FIELDS = (
    "name",
    "kind",
    "status",
    "description",
    "state_dim",
    "action_dim",
    "cameras",
    "design_dir",
    "urdf",
    "usd",
    "usd_ros",
    "notes",
)
MODEL_EDIT = ("name", "notes", "status", "robot_id", "dataset_id")


def wilson(k, n, z=1.96):
    if not n:
        return (None, None)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (c - h, c + h)


def phase_report(outputs: Path, run_id: str) -> dict | None:
    """`outputs/<run>/phase_report.json` do `phase_train.py` ghi (spec 009 US2): tỉ lệ khâu dự kiến và đạt được. None khi run
    không bật lấy mẫu theo khâu."""
    j = read_json(outputs / run_id / "phase_report.json")
    return j if isinstance(j, dict) else None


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


def is_native_groot(path: Path) -> bool:
    """Checkpoint gốc của Isaac-GR00T (`checkpoint-<step>`): có processor_config.json + statistics.json; config.json có
    thể thiếu (kho trên Hugging Face chỉ giữ experiment_cfg/)."""
    return (path / "processor_config.json").is_file() and (path / "statistics.json").is_file()


def checkpoint_paths(run):
    if not run:
        return {}
    models = {p.name: p / "pretrained_model" for p in run.glob("checkpoints/*") if p.is_dir() and p.name.isdigit()}
    for p in run.glob("checkpoint-*"):
        step = p.name.removeprefix("checkpoint-")
        if step.isdigit() and ((p / "config.json").is_file() or is_native_groot(p)):
            models[step] = p
    return dict(sorted(models.items(), key=lambda item: int(item[0])))


def native_groot_dims(cfg: dict, pcfg: dict, stats: dict) -> dict:
    """Số chiều của checkpoint GR00T gốc từ config.json, processor_config.json, statistics.json (đã đọc). Indexer của lab
    và bước nhập từ Hugging Face dùng chung để hai bên đọc giống nhau. Camera `head` đổi thành camera1 như dataset của
    lab; chunk là số bước action embodiment dùng (delta_indices), không có thì action_horizon của model."""
    sd = ad = extra_dim = None
    emb_stats = stats.get("new_embodiment") or (next(iter(stats.values())) if stats else {})
    if isinstance(emb_stats, dict):
        state_groups = emb_stats.get("state") or {}
        st_grp = state_groups.get("joints") or next(iter(state_groups.values()), {})
        ac_grp = next(iter((emb_stats.get("action") or {}).values()), {})
        extra_grp = state_groups.get("extra") or {}
        if isinstance(extra_grp.get("min"), list):
            extra_dim = len(extra_grp["min"])
        if isinstance(st_grp, dict) and isinstance(st_grp.get("min"), list):
            sd = len(st_grp["min"])
        if isinstance(ac_grp, dict) and isinstance(ac_grp.get("min"), list):
            ad = len(ac_grp["min"])
    mcfg = ((pcfg.get("processor_kwargs") or {}).get("modality_configs") or {}).get("new_embodiment") or {}
    vkeys = (mcfg.get("video") or {}).get("modality_keys") or []
    cams = ["camera1" if key == "head" else str(key) for key in vkeys]
    deltas = (mcfg.get("action") or {}).get("delta_indices")
    chunk = len(deltas) if isinstance(deltas, list) and deltas else cfg.get("action_horizon")
    return {"model_type": "groot", "state_dim": sd, "action_dim": ad, "cameras": cams,
            "chunk_size": chunk if isinstance(chunk, int) else None, "extra_dim": extra_dim}


def _native_groot_dims(pm: Path, c: dict) -> tuple[str | None, int | None, int | None, list[str], int | None, int | None]:
    """Extract (model_type, state_dim, action_dim, cameras, chunk_size, extra_dim) from native NVIDIA Isaac-GR00T checkpoint-<step>."""
    is_native = c.get("model_type") == "gr00t_n1d7" or (pm / "processor_config.json").is_file()
    if not is_native:
        return None, None, None, [], None, None
    d = native_groot_dims(c, read_json(pm / "processor_config.json") or {}, read_json(pm / "statistics.json") or {})
    return d["model_type"], d["state_dim"], d["action_dim"], d["cameras"], d["chunk_size"], d["extra_dim"]


def read_model_dir(path: Path):
    """Describe a pretrained_model directory from its config.json (type, dims, cameras, chunk)."""
    c = read_json(path / "config.json")
    if not isinstance(c, dict):
        if not is_native_groot(path):
            return None
        c = {}
    inp, outp = c.get("input_features", {}), c.get("output_features", {})
    mtype = c.get("type")
    sdim = ((inp.get("observation.state") or {}).get("shape") or [None])[0]
    adim = ((outp.get("action") or {}).get("shape") or [None])[0]
    cams = [k.split(".")[-1] for k in inp if k.startswith("observation.images.")]
    chunk = c.get("chunk_size")
    extra_dim = None
    if not mtype or sdim is None:
        ng_type, ng_sd, ng_ad, ng_cams, ng_chunk, extra_dim = _native_groot_dims(path, c)
        if ng_type:
            mtype = mtype or ng_type
            sdim = sdim if sdim is not None else ng_sd
            adim = adim if adim is not None else ng_ad
            cams = cams or ng_cams
            chunk = chunk if chunk is not None else ng_chunk
    if mtype == "act" and sdim is not None:
        sdim -= (read_json(path / "studio_inputs.json") or {}).get("extra_dim", 0)
    weights = sum(f.stat().st_size for f in path.glob("model*.safetensors") if f.is_file())
    return {
        "model_type": mtype,
        "state_dim": sdim,
        "extra_dim": extra_dim,
        "action_dim": adim,
        "cameras": cams,
        "chunk_size": chunk,
        "n_action_steps": c.get("n_action_steps"),
        "size_bytes": weights or None,
    }


def _num(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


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


def load_design_robots(design: Path) -> dict[str, dict]:
    """Đọc metadata robot từ các thư mục trong `design/` (`robot.json`, hoặc tự nhận từ file `.urdf`/`.usd`)."""
    out: dict[str, dict] = {}
    if not design.is_dir():
        return out
    for d in sorted(design.iterdir()):
        if not d.is_dir() or d.name.startswith(("_", ".")):
            continue
        meta_file = d / "robot.json"
        if meta_file.is_file():
            raw = read_json(meta_file)
            items = raw.get("robots") if isinstance(raw, dict) and isinstance(raw.get("robots"), list) else raw
            entries = items if isinstance(items, list) else ([items] if isinstance(items, dict) else [])
            for item in entries:
                if not isinstance(item, dict):
                    continue
                rid = str(item.get("id") or d.name).strip()
                if not rid:
                    continue
                entry = {**item}
                entry.setdefault("name", rid)
                entry.setdefault("design_dir", d.name)
                out[rid] = entry
            continue
        urdf_files = sorted(
            (p for p in d.rglob("*.urdf") if "meshes" not in p.relative_to(d).parts),
            key=lambda p: (len(p.relative_to(d).parts), p.as_posix().lower()),
        )
        usd_files = sorted(
            (p for p in d.rglob("*") if p.is_file() and p.suffix.lower() in (".usd", ".usda")),
            key=lambda p: (len(p.relative_to(d).parts), p.as_posix().lower()),
        )
        urdf = urdf_files[0].relative_to(d).as_posix() if urdf_files else None
        usd = usd_files[0].relative_to(d).as_posix() if usd_files else None
        if urdf or usd:
            # Một thư mục có thể là của nhiều robot trong registry (design/yellowarm: humanoid_yellowarm và yellowarm):
            # nhận đủ các robot đó, không chỉ robot trùng tên thư mục; thư mục không có trong registry thì lấy tên thư mục.
            ids = [rid for rid, r in ROBOTS.items() if r.get("design_dir") == d.name] or [d.name]
            for rid in ids:
                out[rid] = {
                    "name": rid,
                    "kind": "arm",
                    "status": "design",
                    "design_dir": d.name,
                    "urdf": urdf,
                    "usd": usd,
                    "_guessed": True,  # chỉ là giá trị đoán từ file: metadata của registry (nếu có) thắng
                }
    return out


class StudioIndex:
    """Hiện thực `StudioIndexer`: quét thư mục dữ liệu, dựng lại các bảng chỉ mục của DB riêng."""

    def __init__(self, paths: StudioPaths, hf_records=None):
        self.paths = paths
        self.hf_records = hf_records

    # ------------------------------------------------------------------------------------------- robots / tasks
    def _insert_robot(self, con, rid, m, source, hidden):
        self.paths.require_assets()
        design = self.paths.design
        d = design / m["design_dir"] if m.get("design_dir") else None
        urdf = m.get("urdf") if d and exists_rel(d, m.get("urdf")) else None
        usd = m.get("usd") if d and exists_rel(d, m.get("usd")) else None
        usd_ros = m.get("usd_ros") if d and exists_rel(d, m.get("usd_ros")) else None
        emb = None
        if d:
            for name in ("embodiment.yaml", "embodiment_pan_tilt.yaml", "robot.yaml"):
                p = d / name
                if p.exists():
                    try:
                        emb = yaml.safe_load(p.read_text(encoding="utf-8"))
                    except yaml.YAMLError:
                        emb = None
                    break
        if rid == "humanoid_yellowarm":
            emb = read_json(self.paths.humanoid_json)

        def rel(p):
            # Như bản cũ sau PR #27 (Dũng): đường dẫn asset giữ tương đối `<design>/<design_dir>/`.
            return Path(p).as_posix()

        con.execute(
            "INSERT OR REPLACE INTO robot (id,name,kind,status,description,state_dim,action_dim,cameras,design_dir,urdf,"
            "usd,embodiment,notes,source,hidden,usd_ros,sensors) VALUES (" + ",".join("?" * 17) + ")",
            (
                rid,
                m["name"],
                m.get("kind") or "other",
                m.get("status") or "design",
                m.get("description"),
                m.get("state_dim"),
                m.get("action_dim"),
                jdump(m.get("cameras") or []),
                (m["design_dir"] if d and d.exists() else None),  # tên thư mục trong design/ (như bản cũ sau PR #27)
                rel(urdf) if urdf else None,
                rel(usd) if usd else None,
                jdump(emb) if emb else None,
                m.get("notes"),
                source,
                int(hidden),
                rel(usd_ros) if usd_ros else None,
                jdump(m.get("sensors") or {}),
            ),
        )

    def index_robots(self, con):
        self.paths.require_assets()
        if "sensors" not in {column[1] for column in con.execute("PRAGMA table_info(robot)")}:
            con.execute("ALTER TABLE robot ADD COLUMN sensors TEXT")
        design = self.paths.design
        user = {r["id"]: r for r in rows(con, "SELECT * FROM robot_user")}
        for rid, m in load_design_robots(design).items():
            # Robot có mặt khi thư mục của nó nằm trong design/; metadata (status, kind, camera, state/action dim) lấy từ
            # registry làm nền, `robot.json` ghi đè registry, giá trị đoán từ file chỉ dùng khi registry không có.
            reg = {k: v for k, v in ROBOTS.get(rid, {}).items() if v is not None}
            meta = {**m, **reg} if m.pop("_guessed", False) else {**reg, **m}
            u = user.get(rid)
            merged = {**meta, **(jload(u["data"], {}) if u else {})}
            self._insert_robot(con, rid, merged, "disk+user" if u and u["data"] else "disk", bool(u and u["hidden"]))
        for rid, u in user.items():  # robots created by the user
            if u["custom"]:
                self._insert_robot(con, rid, jload(u["data"], {}), "user", bool(u["hidden"]))

    def index_tasks(self, con):
        # Tác vụ có sẵn + tác vụ người dùng thêm từ web (`<data_root>/tasks/<id>.json`, không đè id có sẵn).
        for tid, t in {**load_user_tasks(self.paths.data_root), **TASKS}.items():
            con.execute(
                "INSERT OR REPLACE INTO task VALUES (?,?,?,?,?,?,?,?,?)",
                (
                    tid,
                    t["name"],
                    t["robot_id"],
                    t["status"],
                    t["description"],
                    jdump(t["levels"]),
                    jdump(t["splits"]),
                    jdump(t["seeds"]),
                    t["sim_script"],
                ),
            )

    # ------------------------------------------------------------------------------------------- datasets
    def index_datasets(self, con):
        from src.services.training_inputs import describe_features

        columns = {column[1] for column in con.execute("PRAGMA table_info(dataset)")}
        for column in ("features", "sensors"):
            if column not in columns:
                con.execute(f"ALTER TABLE dataset ADD COLUMN {column} TEXT")
        root = self.paths.require_root()
        stats = (read_json(self.paths.results / "dataset_stats.json") or {}).get("sets", {})
        datasets = self.paths.datasets
        if not datasets.exists():
            return
        user_tasks = load_user_tasks(self.paths.data_root)
        for d in sorted(p for p in datasets.iterdir() if p.is_dir()):
            info = read_json(d / "meta" / "info.json")
            if not info:
                continue
            feats = info.get("features", {})
            st = feats.get("observation.state", {})
            ac = feats.get("action", {})
            sources_path = d / "meta/sources.json"
            sources = json.loads(sources_path.read_text(encoding="utf-8")) if sources_path.is_file() else None
            features, sensors = describe_features(feats, sources)
            cams = [k.removeprefix("observation.images.") for k in feats if k.startswith("observation.images.")]
            rtype = info.get("robot_type")
            status, note = "ok", None
            if d.name.endswith("_dropframes"):
                status, note = (
                    "superseded",
                    "Bản cũ: bộ encode video streaming làm rơi frame (ảnh lệch 1–2 frame); đã có bản sửa.",
                )
            # Tác vụ ghi trong meta/studio.json (job sinh dữ liệu, ADR-015) thắng tên thư mục: dataset shop sinh từ web có tên
            # `dual_orca_pick_<set>_all` như dataset gắp.
            origin_task = (read_origin(d) or {}).get("task_id")
            if origin_task == "franka_shelf_pick":
                origin_task = "shelfpicking_local_data"
            task_id = origin_task if origin_task in TASKS or origin_task in user_tasks else task_for_dataset(d.name)
            if task_id and task_id in TASKS and TASKS[task_id]["status"] == "deprecated" and status == "ok":
                status = "deprecated"
            # robot_type của LeRobot chỉ khớp robot có sẵn; dataset của robot người dùng thêm (vd. so101_follower) lấy robot
            # của tác vụ nó gắn với.
            task_def = (TASKS.get(task_id) or user_tasks.get(task_id) or {}) if task_id else {}
            robot_id = ROBOT_TYPE_TO_ROBOT.get(rtype) or task_def.get("robot_id")
            if rtype == "yellowarm_two_orca_isaac" and {"head_camera_pan_joint", "head_camera_tilt_joint"} <= set(st.get("names") or []):
                robot_id = "yellowarm_orca_dual_u8_pantilt"
            key = d.name.replace("yellowarm_pallet_", "")
            # `stats` của hợp đồng (data_check, cổng 1, màn chi tiết) là thống kê chuẩn hóa của LeRobot (meta/stats.json).
            # Báo cáo độ phủ results/dataset_stats.json chỉ còn là dự phòng cho bộ pallet cũ không có file đó.
            dstat = read_json(d / "meta" / "stats.json") or (
                stats.get(key) if d.name.startswith("yellowarm_pallet_") and not d.name.endswith("_dropframes") else None
            )
            n_vid = sum(1 for _ in (d / "videos").rglob("*.mp4")) if (d / "videos").exists() else 0
            con.execute(
                "INSERT OR REPLACE INTO dataset (id,path,robot_id,task_id,robot_type,status,note,episodes,frames,"
                "fps,n_tasks,state_dim,action_dim,cameras,feature_names,size_bytes,video_files,stats,features,sensors) "
                "VALUES (" + ",".join("?" * 20) + ")",
                (
                    d.name,
                    str(d.relative_to(root)).replace("\\", "/"),
                    robot_id,
                    task_id,
                    rtype,
                    status,
                    note,
                    info.get("total_episodes"),
                    info.get("total_frames"),
                    info.get("fps"),
                    info.get("total_tasks"),
                    (st.get("shape") or [None])[0],
                    (ac.get("shape") or [None])[0],
                    jdump(cams),
                    jdump({"state": st.get("names"), "action": ac.get("names")}),
                    dir_size(d),
                    n_vid,
                    jdump(dstat) if dstat else None,
                    jdump(features),
                    jdump(sensors),
                ),
            )

    # ------------------------------------------------------------------------------------------- train runs / models
    def index_train_and_models(self, con):
        root, outputs = self.paths.require_root(), self.paths.outputs
        jsons = {}
        for p in self.paths.results.glob("train_*.json"):
            j = read_json(p)
            if isinstance(j, dict) and j.get("run"):
                jsons[j["run"]] = (p, j)
        runs = {}
        if outputs.exists():
            for d in sorted(p for p in outputs.iterdir() if p.is_dir()):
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
            native_type = _native_groot_dims(paths[last], cfg or {})[0] if last else None
            mtype = j.get("model") or (cfg or {}).get("type") or native_type
            ds = None
            if j.get("dataset"):
                ds = Path(str(j["dataset"]).replace("\\", "/")).name
            elif tcfg and not str(j.get("source") or "").startswith("hf:"):
                # checkpoint nhập từ Hugging Face: train_<run>.json đã chốt dataset (null = train trên dữ liệu lab
                # không có); train_config.json khi đó ghi tên dataset ở máy khác, không phải dataset của lab
                ds = ((tcfg.get("dataset") or {}).get("repo_id") or "").split("/")[-1] or None
            steps = j.get("steps") or (tcfg or {}).get("steps")
            bs = j.get("batch_size") or (tcfg or {}).get("batch_size")
            con.execute(
                "INSERT OR REPLACE INTO train_run VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (
                    name,
                    mtype,
                    ds,
                    j.get("init"),
                    steps,
                    bs,
                    int(bool(j.get("finished"))) if j else None,
                    j.get("wall_hours"),
                    j.get("peak_mem_gb_logged"),
                    j.get("final_loss_mean_last5_logs"),
                    j.get("loss_first_log"),
                    jdump(ckpts),
                    last,
                    j.get("command"),
                    j.get("log"),
                    str(pj[0].relative_to(root)).replace("\\", "/") if pj else None,
                ),
            )
            # one model entry per numeric checkpoint
            for step in ckpts:
                pm = paths[step]
                c = read_json(pm / "config.json") or {}
                inp, outp = c.get("input_features", {}), c.get("output_features", {})
                sd = ((inp.get("observation.state") or {}).get("shape") or [None])[0]
                ad = ((outp.get("action") or {}).get("shape") or [None])[0]
                cams = [k.split(".")[-1] for k in inp if k.startswith("observation.images.")]
                dsr = con.execute("SELECT robot_id FROM dataset WHERE id=?", (ds,)).fetchone() if ds else None
                # checkpoint nhập từ Hugging Face train trên dữ liệu lab không có: robot ghi thẳng trong train_<run>.json
                robot_id = (dsr["robot_id"] if dsr else None) or j.get("robot")
                ng_type, ng_sd, ng_ad, ng_cams, ng_chunk, _ = _native_groot_dims(pm, c)
                sd, ad, cams = sd or ng_sd, ad or ng_ad, cams or ng_cams
                if c.get("type") == "act" and sd is not None:
                    sd -= (read_json(pm / "studio_inputs.json") or j).get("extra_dim", 0)
                weight_bytes = sum(f.stat().st_size for f in pm.glob("model*.safetensors") if f.is_file())
                con.execute(
                    "INSERT OR REPLACE INTO model VALUES (" + ",".join("?" * 18) + ")",
                    (
                        f"{name}/{step}",
                        name,
                        step,
                        c.get("type") or ng_type or mtype,
                        ds,
                        robot_id,
                        str(pm.relative_to(root)).replace("\\", "/"),
                        sd,
                        ad,
                        jdump(cams),
                        c.get("chunk_size") or ng_chunk,
                        c.get("n_action_steps"),
                        "final" if step == last else "intermediate",
                        weight_bytes or None,
                        None,
                        None,
                        "disk",
                        0,
                    ),
                )
        self._index_hf_checkpoints(con)

    def _index_hf_checkpoints(self, con):
        """DB-first: đồng bộ các checkpoint đã ghi trong bảng `hf_import` (Neon / SQLite) vào bảng `model` & `train_run`
        kể cả khi server web không lưu file weight trên đĩa."""
        if self.hf_records is None:
            return
        try:
            recs = self.hf_records("checkpoint")
        except Exception:
            return
        for rec in recs:
            mid = getattr(rec, "local_id", None)
            if not mid or con.execute("SELECT 1 FROM model WHERE id=?", (mid,)).fetchone():
                continue
            run_id, step = mid.split("/", 1) if "/" in mid else (mid, "000000")
            repo = str(getattr(rec, "repo", "") or "")
            commit = str(getattr(rec, "commit", "") or "")
            task_id = getattr(rec, "task_id", None)
            emb = str(getattr(rec, "embodiment", "") or "")
            # Thông tin đọc từ kho lúc nhập (bản ghi cũ chưa có thì rỗng: loại model đoán theo tên kho)
            meta = getattr(rec, "meta", None) or {}
            low = repo.lower()
            mtype = meta.get("model_type") or ("smolvla" if "smolvla" in low else "turbovla" if "turbovla" in low else "act" if "act" in low else "groot" if "groot" in low else None)
            robot_id = meta.get("robot_id")
            if not robot_id and task_id:
                tr = con.execute("SELECT robot_id FROM task WHERE id=?", (task_id,)).fetchone()
                robot_id = tr["robot_id"] if tr else (TASKS.get(task_id) or {}).get("robot_id")
            if not robot_id and emb:
                emb_base = emb.split("@", 1)[0]
                robot_id = ROBOT_TYPE_TO_ROBOT.get(emb_base, emb_base)
            # Chỉ gắn dataset khi kho nói rõ checkpoint train trên dataset đó và lab có nó; không đoán theo tác vụ
            # (đoán sai thì tách kết quả trong / ngoài phạm vi train theo dữ liệu không liên quan).
            ds_id = meta.get("dataset_id")
            if ds_id and not con.execute("SELECT 1 FROM dataset WHERE id=?", (ds_id,)).fetchone():
                ds_id = None
            dims = [meta.get(k) if isinstance(meta.get(k), int) else None
                    for k in ("state_dim", "action_dim", "chunk_size", "n_action_steps")]
            cams = [str(c) for c in meta.get("cameras") or []]
            if not con.execute("SELECT 1 FROM train_run WHERE id=?", (run_id,)).fetchone():
                con.execute(
                    "INSERT OR IGNORE INTO train_run VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    (
                        run_id,
                        mtype,
                        ds_id,
                        None,
                        int(step) if step.isdigit() else None,
                        None,
                        1,
                        None,
                        None,
                        None,
                        None,
                        jdump([step]),
                        step,
                        None,
                        None,
                        f"hf:{repo}@{commit}",
                    ),
                )
            con.execute(
                "INSERT OR IGNORE INTO model VALUES (" + ",".join("?" * 18) + ")",
                (
                    mid,
                    run_id,
                    step,
                    mtype,
                    ds_id,
                    robot_id,
                    f"hf:{repo}@{commit}",
                    dims[0],
                    dims[1],
                    jdump(cams),
                    dims[2],
                    dims[3],
                    "final",
                    None,
                    repo.split("/", 1)[-1] if "/" in repo else repo,
                    None,
                    "hf",
                    0,
                ),
            )

    def apply_model_user_layer(self, con):
        root = self.paths.require_root()
        for u in rows(con, "SELECT * FROM model_user"):
            data = jload(u["data"], {})
            if u["custom"]:
                info = read_model_dir(root / data["path"]) if data.get("path") else None
                if not info:
                    continue  # the folder disappeared; keep the entry in model_user so it comes back when it does
                dsr = (
                    con.execute("SELECT robot_id FROM dataset WHERE id=?", (data.get("dataset_id"),)).fetchone()
                    if data.get("dataset_id")
                    else None
                )
                con.execute(
                    "INSERT OR REPLACE INTO model VALUES (" + ",".join("?" * 18) + ")",
                    (
                        u["id"],
                        None,
                        None,
                        info["model_type"],
                        data.get("dataset_id"),
                        data.get("robot_id") or (dsr["robot_id"] if dsr else None),
                        data["path"],
                        info["state_dim"],
                        info["action_dim"],
                        jdump(info["cameras"]),
                        info["chunk_size"],
                        info["n_action_steps"],
                        data.get("status") or "custom",
                        info["size_bytes"],
                        data.get("name"),
                        data.get("notes"),
                        "user",
                        int(bool(u["hidden"])),
                    ),
                )
            else:
                sets = {k: data[k] for k in MODEL_EDIT if k in data}
                sets["hidden"] = int(bool(u["hidden"]))
                # tên cột lấy từ MODEL_EDIT cố định, giá trị qua `?`
                con.execute(
                    "UPDATE model SET " + ",".join(f"{k}=?" for k in sets) + " WHERE id=?", (*sets.values(), u["id"])
                )
                if data:
                    con.execute("UPDATE model SET source='disk+user' WHERE id=?", (u["id"],))

    # ------------------------------------------------------------------------------------------- eval runs
    def index_evals(self, con):
        for p in sorted(self.paths.results.glob("*.json")):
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
                task = SIM_TO_TASK.get(
                    Path(str(cfg.get("sim_script", "yellowarm_sim.py")).replace("\\", "/")).name,
                    "cube_in_box" if not cfg.get("sim_script") else None,
                )
                lo, hi = r["wilson95"]
                elo, ehi = wilson(r.get("n_success"), r["n_episodes"])
                ok = int(elo is not None and abs(elo - lo) < 2e-3 and abs(ehi - hi) < 2e-3)
                seeds = cfg.get("seeds") or [cfg.get("seed"), None]
                con.execute(
                    "INSERT OR REPLACE INTO eval_run VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    (
                        r.get("tag") or p.stem,
                        _kind(p.stem),
                        f"{run}/{step}" if run else None,
                        run,
                        step,
                        task,
                        int(lvl) if lvl else None,
                        split,
                        r["n_episodes"],
                        r.get("n_success"),
                        r.get("success_rate"),
                        lo,
                        hi,
                        int(bool(r.get("complete"))),
                        cfg.get("exec_steps"),
                        cfg.get("episode_seconds"),
                        seeds[0],
                        seeds[1] if len(seeds) > 1 else None,
                        int("--smooth" in extra),
                        r.get("infer_ms_mean"),
                        r.get("infer_ms_max"),
                        r.get("vram_peak_gib"),
                        r.get("wall_seconds"),
                        r.get("started"),
                        (r.get("server_info") or {}).get("policy_type"),
                        p.name,
                        ok,
                    ),
                )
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
                con.execute(
                    "INSERT OR REPLACE INTO eval_run VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    (
                        p.stem,
                        "expert",
                        None,
                        None,
                        None,
                        "humanoid_pallet",
                        recs[0].get("level"),
                        recs[0].get("split"),
                        n,
                        k,
                        k / n,
                        lo,
                        hi,
                        1,
                        None,
                        None,
                        min(seeds),
                        max(seeds),
                        0,
                        None,
                        None,
                        None,
                        None,
                        None,
                        "expert",
                        p.name,
                        None,
                    ),
                )

    # ------------------------------------------------------------------------------------------- entry
    def reindex_in(self, con: sqlite3.Connection) -> dict[str, int]:
        for t in INDEX_TABLES:  # chỉ bảng chỉ mục; robot_user / model_user / assignment / job giữ nguyên
            con.execute(f"DELETE FROM {t}")
        self.index_robots(con)
        self.index_tasks(con)
        self.index_datasets(con)
        self.index_train_and_models(con)
        self.index_evals(con)
        self.apply_model_user_layer(con)
        counts = {
            t: con.execute(
                f"SELECT COUNT(*) c FROM {t}" + (" WHERE hidden=0" if t in ("robot", "model") else "")
            ).fetchone()["c"]
            for t in ("robot", "task", "dataset", "train_run", "model", "eval_run")
        }
        con.execute("INSERT OR REPLACE INTO meta VALUES ('indexed_at', ?)", (time.strftime("%Y-%m-%dT%H:%M:%S"),))
        con.execute("INSERT OR REPLACE INTO meta VALUES ('counts', ?)", (jdump(counts),))
        return counts

    def reindex(self) -> ReindexResult:
        t0 = time.time()
        with self.paths.session() as con:
            counts = self.reindex_in(con)
        return ReindexResult(seconds=round(time.time() - t0, 2), counts=counts)


class StudioLossCurves:
    """Hiện thực `LossCurveReader`: đọc log, không cần DB."""

    def __init__(self, paths: StudioPaths, hf_records=None):
        self.paths = paths
        self.hf_records = hf_records

    def loss_curve(self, run_id: str, max_points: int = 400) -> LossCurve:
        """Parse `step:20K smpl:.. loss:0.109` lines from logs/train_<run>*.log (plus *_resume). Returns [[step, loss]]."""
        root, logs = self.paths.require_root(), self.paths.logs
        pts: dict[int, float] = {}
        for checkpoint in checkpoint_paths(self.paths.outputs / run_id).values():
            history = read_json(checkpoint / "trainer_state.json") or {}
            for entry in history.get("log_history", []):
                if isinstance(entry.get("step"), int) and isinstance(entry.get("loss"), (int, float)):
                    pts[entry["step"]] = entry["loss"]
        files = [p for p in sorted(logs.glob(f"train_{run_id}*.log")) if not p.name.startswith(f"train_{run_id}_try")]
        j = read_json(self.paths.results / f"train_{run_id}.json")  # runs started from the studio log to logs/studio/
        if j and j.get("log") and (root / j["log"]).exists() and (root / j["log"]) not in files:
            files.append(root / j["log"])
        for p in files:
            for m in LOSS_RE.finditer(p.read_bytes()):
                step = float(m.group(1)) * {b"": 1, b"K": 1000, b"M": 1_000_000}[m.group(2)]
                pts[int(step)] = float(m.group(3))
        arr = sorted(pts.items())
        if len(arr) > max_points:
            stride = len(arr) / max_points
            arr = [arr[int(i * stride)] for i in range(max_points)] + [arr[-1]]
        return LossCurve(run=run_id, points=[(s, v) for s, v in arr])

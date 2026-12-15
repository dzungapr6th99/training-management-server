"""Chạy cả luồng từ web (spec 005): job sinh dữ liệu, test sim, cổng 2; trạng thái thiết bị.

Mọi job đi qua hàng đợi chung của `StudioJobs` (một job một lúc, `gpu=True`), như job train và job FR3. Lệnh dựng từ cấu
hình của máy này (`STUDIO_TRAIN_PYTHON`, `STUDIO_ISAAC_PYTHON`, `STUDIO_SIM_SCRIPTS_DIR`); thiếu thì báo đúng biến, không ghi
job. Đầu ra nằm dưới `STUDIO_DATA_ROOT` để chỉ mục thấy (job xong thì reindex, `StudioJobs._finish`).

Luật giữ nguyên: model không qua cổng 1 thì không test sim / cổng 2 (constitution II, như FR3). Deploy ở job cổng 2 là
"deploy để đánh giá": bundle vào namespace sim của backend Jetson (`/yellowarm_sim/*`), chưa có báo cáo cổng 2 vì chính
job này tạo báo cáo đó (kế hoạch 4h); không có đường nào ở đây gửi lệnh tới robot thật (NFR1).
"""

from __future__ import annotations

import json
import re
import socket
import sys
import time
import zipfile
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import get_args
from urllib.error import URLError
from urllib.request import urlopen

from src.models.flow import (
    CombineJobRequest,
    DeviceStatus,
    FlowJobSubmitted,
    Gate2JobRequest,
    GenerateJobRequest,
    JobCase,
    JobCases,
    ShelfAnnotationsResponse,
    ShelfBenchmark,
    ShelfBenchmarkRequest,
    ShelfCompareResponse,
    ShelfCurateRequest,
    ShelfCurateResponse,
    ShelfEvalRequest,
    ShelfEvalSummary,
    ShelfEvaluated,
    ShelfFinalTestRequest,
    ShelfGenerateJobRequest,
    ShelfStatus,
    Shop2BenchJobRequest,
    Shop2Benchmark,
    Shop2BenchRun,
    Shop2Bundle,
    Shop2CaseFile,
    Shop2Criterion,
    Shop2EvalOptions,
    Shop2Inputs,
    ShopkeeperRun,
    SimTestJobRequest,
)
from src.models.training import StudioConflictError, StudioInvalidError
from src.services import eval_package as pkg
from src.services import shelf_eval as se
from src.services.dataset_origin import read_origin
from src.services.deploy_build_check import result_path as deploy_build_result
from src.services.shelf_scope import APPLIED, check_ranges
from src.services.shopkeeper_eval import read_bench_runs
from src.services.shopkeeper_eval import read_runs as read_shopkeeper_runs
from src.services.studio_db import StudioPaths, one
from src.services.studio_registry import TASKS

HERE = Path(__file__).resolve().parent
FLOW_RUNNER = HERE / "flow_runner.py"
GATE2_REPORT = HERE / "gate2_report.py"
SAFE = re.compile(r"[^A-Za-z0-9_-]+")
SIM_FLAG = {"dual_orca_pick": "pick", "dual_orca_shop": "shop"}
EPISODE_SECONDS = {"dual_orca_pick": 8.0, "dual_orca_shop": 24.0}  # như các lượt đã chạy (results/*.json)
SEED_BASE = {"train": 0, "validation": 50000}
PUBLIC_TEST_SEED = 100000  # bộ test công khai; lab đặt STUDIO_TEST_SEED_BASE riêng (ADR-015)
SHOP_ITEMS = ("cola", "soda", "chips", "teddy")
EXEC_STEPS = 10
SHOP2_CASES_SCHEMA = "shop2-fr2-cases/1"  # shop2_sim.py --fr2-build
SHOP2_ROBOT_DIM = {"u8": 46, "twinbelt": 49}  # "robot" của bộ case (không ghi = u8) → số chiều state/action của bundle
SHOP2_FR2_MIN = 0.8  # PRD P-1: success ≥ 80 % trên vật đã thấy; cổng 2 của bundle chỉ chạy sau FR2 đạt mức này
SHOP2_BENCH_SCHEMA = "shop2-bench/1"  # shop2_sim.py --bench-build: <root>/benchmarks/shop2/<version>/<split>
SHOP2_KIND_CASE = {"single": "single", "chain_expert": "chain", "chain_policy": "chain"}  # loại lượt → loại case cần
# Khối seed của job sinh dữ liệu: worker a dùng base+0 (sạch) / base+20000 (DART), worker b base+10000 / base+30000, mỗi
# khối tối đa 1000 lần thử. App chọn base đầu tiên mà cả bốn khối chưa có seed nào đã dùng (dual_orca_gen_*.jsonl dưới
# logs/ và job sinh dữ liệu đang chờ / chạy), để bộ mới không lặp bố cục của bộ cũ (2026-11-25: base 0 cố định thì
# lần sinh thứ hai trùng hệt lần đầu).
SEED_BLOCK = 1000
WORKER_OFFSETS = (0, 10000, 20000, 30000)
SEED_SLOTS = {"train": range(0, 10000, SEED_BLOCK), "validation": range(50000, 60000, SEED_BLOCK)}
# Shelf picking (bước Chuẩn bị): mỗi job một khối seed 5 000 (đủ cho 1 000 demo × tối đa 3 lần thử); khối đã dùng = có job
# shelf trước đó (mọi trạng thái) hoặc có episode trong datasets/raw/franka_shelf_* (bộ ghi ngoài app).
SHELF_TASK = "franka_shelf_pick"
SHELF_BLOCK = 5000
SHELF_SLOTS = {"train": range(0, 40000, SHELF_BLOCK), "validation": range(50000, 90000, SHELF_BLOCK)}
# Kịch bản (benchmark): dev từ seed 90 000 (1 000 mỗi phiên bản), test từ 100 000 (10 000 mỗi phiên bản); dataset không
# bao giờ dùng các dải này.
BENCH_SEED = {"dev": (90000, 1000), "test": (100000, 10000)}
MIN_REASON = 15
BASE_STATE_DIM = 18  # state của robot hai tay (dual_orca_*); model dùng mã món có thêm len(SHOP_ITEMS) số


@dataclass(frozen=True)
class DeviceConfig:
    instance_role: str = "lab"
    host: str | None = None
    user: str | None = None
    identity_file: str | None = None
    agent_url: str | None = None
    device_label: str | None = None
    ros_distro: str = "jazzy"

    @property
    def configured(self) -> bool:
        return bool(self.host and self.agent_url)


class FlowJobService:
    def __init__(self, paths: StudioPaths, jobs, repository, gate1, *, isaac_python: Path | None, scripts_dir: Path,
                 device: DeviceConfig, http_get=None, test_seed: int | None = None,
                 gpu_cost_per_hour: float | None = None, annotator=None):
        """`test_seed`: seed đầu của bộ test của lab (`STUDIO_TEST_SEED_BASE`, ADR-015); None = bộ công khai 100 000."""
        self.paths, self.jobs, self.repository, self.gate1 = paths, jobs, repository, gate1
        self.isaac_python, self.scripts, self.device = isaac_python, scripts_dir, device
        self.test_seed = test_seed if test_seed is not None else PUBLIC_TEST_SEED
        self.test_seeds = "lab" if test_seed is not None else "public"
        self.gpu_cost_per_hour = gpu_cost_per_hour
        self._annotator = annotator
        self._http_get = http_get or _http_get_json

    # ------------------------------------------------------------------ kiểm môi trường
    def _train_python(self) -> Path:
        py = self.paths.train_python
        if not (py and py.is_file()):
            raise StudioInvalidError("máy này chưa có môi trường train (STUDIO_TRAIN_PYTHON)")
        return py

    def _isaac(self) -> Path:
        if not (self.isaac_python and self.isaac_python.is_file()):
            raise StudioInvalidError("máy này chưa cấu hình Python của Isaac Sim (STUDIO_ISAAC_PYTHON)")
        return self.isaac_python

    def _script(self, name: str) -> Path:
        p = self.scripts / name
        if not p.is_file():
            raise StudioInvalidError(f"không thấy {name} trong thư mục script sim (STUDIO_SIM_SCRIPTS_DIR)")
        return p

    def _sim(self, task_id: str) -> Path:
        return self._script(Path(TASKS[task_id]["sim_script"]).name)

    def _no_running(self, jtype: str, key: str, value: str) -> None:
        with self.paths.session() as con:
            dup = one(con, f"SELECT id FROM job WHERE type=? AND status IN ('queued','running') AND "
                           f"json_extract(params, '$.{key}')=?", (jtype, value))
        if dup:
            raise StudioConflictError(f"đã có job {jtype} '{value}' đang chờ / chạy (#{dup['id']})")

    # ------------------------------------------------------------------ model
    def _models(self, task_id: str, model_id: str | None, routes: dict[str, str]) -> list[tuple[str | None, object]]:
        """[(món hoặc None, model)]. Một model, hoặc (chỉ shop) đủ 4 món → model; mỗi model phải qua cổng 1."""
        if bool(model_id) == bool(routes):
            raise StudioInvalidError("chọn một model, hoặc (tác vụ shop) một model cho mỗi món")
        if routes:
            if task_id != "dual_orca_shop":
                raise StudioInvalidError("chọn model theo món chỉ dùng cho tác vụ shop (ACT + coordinator)")
            if sorted(routes) != sorted(SHOP_ITEMS):
                raise StudioInvalidError(f"cần đúng một model cho mỗi món: {', '.join(SHOP_ITEMS)}")
            pairs = [(item, routes[item]) for item in SHOP_ITEMS]
        else:
            pairs = [(None, model_id)]
        out = []
        for item, mid in pairs:
            d = self.repository.get_model(mid)
            if d is None:
                raise LookupError(f"model '{mid}' không tồn tại")
            m = d.model
            if not m.path:
                raise StudioInvalidError(f"model '{mid}' không có checkpoint trên máy này")
            robot = TASKS[task_id]["robot_id"]
            if m.robot_id and m.robot_id != robot:
                raise StudioInvalidError(f"model '{mid}' của robot '{m.robot_id}', task {task_id} dùng '{robot}'")
            self._check_gate1(mid)
            out.append((item, m))
        if len(out) > 1 and any((m.model_type or "").lower() == "turbovla" for _, m in out):
            raise StudioInvalidError("coordinator của tác vụ shop chưa chạy được TurboVLA; chọn một model TurboVLA cho "
                                     "cả tác vụ, hoặc ACT / SmolVLA cho từng món")
        return out

    def _check_gate1(self, model_id: str) -> None:
        if self.gate1 is None:
            return
        r = self.gate1.check(model_id)
        if r is not None and not r.passed:
            failed = "; ".join(f"{c.name}: {c.reason}" for c in r.checks if c.status == "fail")
            raise StudioInvalidError(f"model '{model_id}' không qua kiểm tra tĩnh nên không chạy bước sau: {failed}")

    def _label(self, models, label: str | None) -> str:
        if label:
            return label
        if len(models) == 1:
            return SAFE.sub("_", models[0][1].id).strip("_")
        return "coord_" + SAFE.sub("_", models[0][1].run_id or models[0][1].id).strip("_")

    def _used_seeds(self, root: Path) -> set[int]:
        used: set[int] = set()
        for f in (root / "logs").glob("dual_orca_gen_*.jsonl"):
            for line in f.read_text(encoding="utf-8", errors="replace").splitlines():
                try:
                    used.add(int(json.loads(line)["seed"]))
                except (ValueError, KeyError, TypeError):
                    continue
        with self.paths.session() as con:
            rows = con.execute("SELECT params FROM job WHERE type='generate' AND status IN ('queued','running')").fetchall()
        for row in rows:
            base = (json.loads(row[0] or "{}") or {}).get("seed_base")
            if isinstance(base, int):
                used.update(base + o + k for o in WORKER_OFFSETS for k in range(SEED_BLOCK))
        return used

    def _seed_base(self, root: Path, seed_range: str) -> int:
        used = self._used_seeds(root)
        for base in SEED_SLOTS[seed_range]:
            if not any(base + o + k in used for o in WORKER_OFFSETS for k in range(SEED_BLOCK)):
                return base
        raise StudioConflictError(f"dải seed {seed_range} đã dùng hết {len(SEED_SLOTS[seed_range])} khối; gộp các bộ đã "
                                  "có (gộp dataset) hoặc dùng dải còn lại")

    def _state_dim(self, root: Path, m) -> int | None:
        """Số chiều state của checkpoint: chỉ mục (`model.state_dim`), không có thì config.json của lerobot; None khi
        không đọc được."""
        if isinstance(getattr(m, "state_dim", None), int):
            return m.state_dim
        try:
            cfg = json.loads((root / m.path / "config.json").read_text(encoding="utf-8"))
            return int(cfg["input_features"]["observation.state"]["shape"][0])
        except (OSError, ValueError, KeyError, TypeError, IndexError):
            return None

    def _item_code(self, root: Path, models) -> bool:
        """True khi các model được huấn luyện với mã món (state thêm 4 số, `combine_datasets.py --item-code`)."""
        coded = {self._state_dim(root, m) == BASE_STATE_DIM + len(SHOP_ITEMS) for _, m in models}
        if len(coded) > 1:
            raise StudioInvalidError("không trộn model có mã món với model không có mã món trong một lượt")
        item_code = coded.pop()
        if item_code and models[0][0] is None:
            raise StudioInvalidError("model này cần mã món nên chạy qua coordinator: chọn nó cho cả bốn món (tác vụ shop)")
        return item_code

    # ------------------------------------------------------------------ US1 sinh dữ liệu
    def submit_generate(self, req: GenerateJobRequest) -> FlowJobSubmitted:
        py = self._train_python()
        self._isaac()
        pipeline = self._script("dual_orca_pipeline.py")
        self._sim(req.task_id)
        if req.randomize and req.task_id != "dual_orca_shop":
            raise StudioInvalidError("randomization hiện chỉ có ở sim shop")
        root = self.paths.require_root()
        ds = f"dual_orca_pick_{req.set_name}_all"
        if (root / "datasets" / "lerobot" / ds).exists() or (root / "datasets" / "raw" / ds).exists():
            raise StudioConflictError(f"dataset {ds} đã có; chọn tên bộ khác (app không ghi đè dữ liệu cũ)")
        self._no_running("generate", "set", req.set_name)
        seed_base = self._seed_base(root, req.seed_range)
        cmd = [str(py), "-u", str(pipeline), "--task", SIM_FLAG[req.task_id], "--set", req.set_name,
               "--clean", str(req.clean), "--dart", str(req.dart), "--seed-base", str(seed_base),
               "--stop-after", "convert", "--monitor-port", "0", "--data-root", str(root)]
        if req.randomize:
            cmd.append("--randomize")
        result = f"datasets/lerobot/{ds}"
        params = {"set": req.set_name, "task_id": req.task_id, "episodes": 2 * (req.clean + req.dart),
                  "seed_range": req.seed_range, "seed_base": seed_base, "randomize": req.randomize,
                  "dataset": ds, "result": result, "instance_role": self.device.instance_role}
        jid = self.jobs.submit("generate", req.set_name, cmd, params, gpu=True)
        return FlowJobSubmitted(id=jid, name=req.set_name, result=result)

    # ------------------------------------------------------------------ shelf picking: sinh dataset theo phạm vi
    def _shelf_used_blocks(self, root: Path) -> set[int]:
        used: set[int] = set()
        with self.paths.session() as con:
            rows = con.execute("SELECT params FROM job WHERE type='generate'").fetchall()
        for row in rows:
            p = json.loads(row[0] or "{}") or {}
            if p.get("task_id") == SHELF_TASK and isinstance(p.get("seed_base"), int):
                used.add(p["seed_base"] // SHELF_BLOCK)
        for f in (root / "datasets" / "raw").glob("franka_shelf_*/episode_*.npz"):
            try:
                used.add(int(f.stem.split("_")[-1]) // SHELF_BLOCK)
            except ValueError:
                continue
        return used

    def submit_generate_shelf(self, req: ShelfGenerateJobRequest) -> FlowJobSubmitted:
        py = self._train_python()
        isaac = self._isaac()
        pipeline = self._script("shelf_pipeline.py")
        self._sim(SHELF_TASK)
        errors = check_ranges(req.ranges)
        if errors:
            raise StudioInvalidError("phạm vi không hợp lệ: " + "; ".join(errors))
        root = self.paths.require_root()
        ds = f"franka_shelf_{req.name}"
        if (root / "datasets" / "lerobot" / ds).exists() or (root / "datasets" / "raw" / ds).exists():
            raise StudioConflictError(f"dataset {ds} đã có; chọn tên bộ khác (app không ghi đè dữ liệu cũ)")
        self._no_running("generate", "set", req.name)
        used = self._shelf_used_blocks(root)
        free = [b for b in SHELF_SLOTS[req.seed_range] if b // SHELF_BLOCK not in used]
        if not free:
            raise StudioConflictError(f"dải seed {req.seed_range} của shelf picking đã dùng hết khối")
        seed_base = free[0]
        ranges = {g: [float(lo), float(hi)] for g, (lo, hi) in req.ranges.items()}
        cmd = [str(py), "-u", str(pipeline), "--isaac", str(isaac), "--raw", str(root / "datasets" / "raw" / ds),
               "--out", str(root / "datasets" / "lerobot" / ds), "--repo-id", f"local/{ds}", "--demos", str(req.demos),
               "--seed-base", str(seed_base), "--ranges", json.dumps(ranges, separators=(",", ":"))]
        result = f"datasets/lerobot/{ds}"
        randomize = any(lo != hi for g, (lo, hi) in ranges.items() if g in APPLIED)
        params = {"set": req.name, "task_id": SHELF_TASK, "episodes": req.demos, "seed_range": req.seed_range,
                  "seed_base": seed_base, "randomize": randomize, "ranges": ranges, "preset": req.preset,
                  "dataset": ds, "result": result, "instance_role": self.device.instance_role}
        jid = self.jobs.submit("generate", req.name, cmd, params, gpu=True)
        return FlowJobSubmitted(id=jid, name=req.name, result=result)

    # ------------------------------------------------------------------ shelf picking: benchmark, đánh giá, Final Test
    def _bench_manifest(self, version: str, split: str) -> tuple[Path, dict]:
        f = se.benchmark_dir(self.paths.require_root(), version) / f"{split}.json"
        if not f.is_file():
            raise LookupError(f"benchmark {version} chưa có split {split}")
        return f, json.loads(f.read_text(encoding="utf-8"))

    def _shelf_model(self, model_id: str):
        d = self.repository.get_model(model_id)
        if d is None:
            raise LookupError(f"model '{model_id}' không tồn tại")
        m = d.model
        if m.robot_id and m.robot_id != TASKS[SHELF_TASK]["robot_id"]:
            raise StudioInvalidError(f"model '{model_id}' của robot '{m.robot_id}', không phải shelf picking (Franka FR3)")
        if not m.path:
            raise StudioInvalidError(f"model '{model_id}' không có checkpoint trên máy này")
        self._check_gate1(model_id)
        return m

    @staticmethod
    def _shelf_label(model_id: str | None) -> str:
        return SAFE.sub("_", model_id).strip("_") if model_id else "expert"

    def submit_shelf_benchmark(self, req: ShelfBenchmarkRequest) -> FlowJobSubmitted:
        isaac = self._isaac()
        sim = self._sim(SHELF_TASK)
        root = self.paths.require_root()
        out = se.benchmark_dir(root, req.version) / f"{req.split}.json"
        if out.exists():
            raise StudioConflictError(f"benchmark {req.version} đã có split {req.split}; phiên bản không ghi đè")
        name = f"bench_{req.version}_{req.split}"
        self._no_running("shelfbench", "name", name)
        start, step = BENCH_SEED[req.split]
        seed = start + step * (int(req.version[1:]) - 1)
        sim_suites = [s for s in (req.suites or []) if not s.startswith("F")]
        cmd = ["cmd", "/c", str(isaac), str(sim), "--headless", "--mode", "scenarios", "--split", req.split,
               "--per-suite", str(req.per_suite), "--seed", str(seed), "--out", str(out),
               *(["--suites", ",".join(sim_suites)] if sim_suites else [])]
        params = {"name": name, "task_id": SHELF_TASK, "version": req.version, "split": req.split,
                  "per_suite": req.per_suite, "seed_start": seed, "result": out.relative_to(root).as_posix()}
        jid = self.jobs.submit("shelfbench", name, cmd, params, gpu=True)
        return FlowJobSubmitted(id=jid, name=name, result=params["result"])

    def _submit_eval(self, version: str, split: str, model_id: str | None, suites: list[str],
                     extra: dict) -> FlowJobSubmitted:
        py = self._train_python()
        isaac = self._isaac()
        script = self._script("shelf_eval.py")
        self._sim(SHELF_TASK)
        manifest, _ = self._bench_manifest(version, split)
        root = self.paths.require_root()
        m = self._shelf_model(model_id) if model_id else None
        label = self._shelf_label(model_id)
        results = se.results_dir(root, version, split) / f"{label}.jsonl"
        name = f"shelf_{version}_{split}_{label}"
        self._no_running("shelfeval", "name", name)
        cmd = [str(py), "-u", str(script), "--isaac", str(isaac), "--manifest", str(manifest), "--split", split,
               "--results", str(results)]
        if m is not None:
            cmd += ["--checkpoint", str(root / m.path)]
        if suites:
            cmd += ["--suites", ",".join(suites)]
        if extra.get("early_stop_e01") and split == "dev":
            cmd += ["--early-stop-e01"]
        params = {"name": name, "task_id": SHELF_TASK, "benchmark": version, "split": split, "model_id": model_id,
                  "label": label, "suites": suites, "result": results.relative_to(root).as_posix(), **extra}
        results.parent.mkdir(parents=True, exist_ok=True)  # nhãn trong tên file không đổi ngược được ra model_id
        results.with_suffix(".meta.json").write_text(json.dumps({"model_id": model_id, "label": label}), encoding="utf-8")
        jid = self.jobs.submit("shelfeval", name, cmd, params, gpu=True)
        return FlowJobSubmitted(id=jid, name=name, result=params["result"])

    def submit_shelf_eval(self, req: ShelfEvalRequest) -> FlowJobSubmitted:
        return self._submit_eval(
            req.benchmark,
            "dev",
            req.model_id,
            req.suites,
            {"final": False, "early_stop_e01": req.early_stop_e01},
        )

    def _freezes(self, version: str) -> list[dict]:
        return se.read_jsonl(se.results_dir(self.paths.require_root(), version, "test").parent / "freezes.jsonl")

    def submit_final_test(self, req: ShelfFinalTestRequest, user: str | None) -> FlowJobSubmitted:
        """Đóng băng checkpoint + ngưỡng + manifest rồi chạy split test một lần. Kiểm ở đây (không tin trình duyệt): đủ ba
        xác nhận; đã có lượt dev của chính checkpoint này; còn suite dev chưa Đạt thì lý do ≥ 15 ký tự; benchmark chưa
        thành development evidence; checkpoint chưa có Final Test trên benchmark này."""
        import hashlib

        root = self.paths.require_root()
        if len(req.confirmations) != 3 or not all(req.confirmations):
            raise StudioInvalidError("cần đủ ba xác nhận trước Final Test")
        if (se.benchmark_dir(root, req.benchmark) / "retired.json").is_file():
            raise StudioConflictError(f"benchmark {req.benchmark} đã thành development evidence; cần benchmark mới")
        if any(f.get("model_id") == req.model_id for f in self._freezes(req.benchmark)):
            raise StudioConflictError(f"'{req.model_id}' đã có Final Test trên {req.benchmark}; không chạy lại")
        test_manifest, _ = self._bench_manifest(req.benchmark, "test")
        dev = self._summary(req.benchmark, "dev", req.model_id, req.threshold / 100)
        if dev is None:
            raise StudioInvalidError(f"'{req.model_id}' chưa có lượt Đánh giá (dev) trên {req.benchmark}")
        open_items = [x.suite for x in dev.suites if x.state not in ("pass", "unsupported")]
        if open_items and len(req.reason.strip()) < MIN_REASON:
            raise StudioInvalidError(f"còn suite chưa Đạt ({', '.join(open_items)}): cần lý do ít nhất {MIN_REASON} ký tự")
        freeze = {"model_id": req.model_id, "benchmark": req.benchmark, "threshold": req.threshold,
                  "reason": req.reason.strip(), "open_dev_suites": open_items, "user": user,
                  "manifest_sha256": hashlib.sha256(test_manifest.read_bytes()).hexdigest(),
                  "frozen_at": time.strftime("%Y-%m-%dT%H:%M:%S")}
        out = self._submit_eval(req.benchmark, "test", req.model_id, [], {"final": True, "freeze": freeze})
        path = se.results_dir(root, req.benchmark, "test").parent / "freezes.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as f:
            f.write(json.dumps({**freeze, "job_id": out.id}, ensure_ascii=False) + "\n")
        return out

    def retire_benchmark(self, version: str, user: str | None) -> ShelfBenchmark:
        root = self.paths.require_root()
        d = se.benchmark_dir(root, version)
        if not d.is_dir():
            raise LookupError(f"benchmark {version} không tồn tại")
        (d / "retired.json").write_text(json.dumps({"user": user, "at": time.strftime("%Y-%m-%dT%H:%M:%S"),
                                                    "why": "kết quả Final Test đã dùng để phát triển tiếp"}),
                                        encoding="utf-8")
        return next(ShelfBenchmark(**b) for b in se.list_benchmarks(root) if b["version"] == version)

    def shelf_benchmarks(self) -> list[ShelfBenchmark]:
        return [ShelfBenchmark(**b) for b in se.list_benchmarks(self.paths.require_root())]

    def _train_ranges(self, model_id: str | None) -> dict | None:
        if not model_id:
            return None
        d = self.repository.get_model(model_id)
        ds = getattr(d.model, "dataset_id", None) if d else None
        if not ds:
            return None
        try:
            return json.loads((self.paths.require_root() / "datasets" / "lerobot" / ds / "meta" / "scope.json")
                              .read_text(encoding="utf-8")).get("ranges")
        except (OSError, ValueError):
            return None

    def _summary(self, version: str, split: str, model_id: str | None, threshold: float) -> ShelfEvalSummary | None:
        root = self.paths.require_root()
        records = se.read_jsonl(se.results_dir(root, version, split) / f"{self._shelf_label(model_id)}.jsonl")
        if not records:
            return None
        manifest_path, manifest = self._bench_manifest(version, split)
        frozen = (next((f for f in self._freezes(version) if f.get("model_id") == model_id), None)
                  if split == "test" else None)
        thr = frozen["threshold"] / 100 if frozen else threshold
        s = se.summarize(manifest, records, thr, self._train_ranges(model_id), gpu_cost_per_hour=self.gpu_cost_per_hour)
        cfg_hash = se.run_config_hash(version, split, model_id, manifest_path.read_bytes())
        return ShelfEvalSummary(
            benchmark=version, split=split, label=model_id or "expert", threshold=thr,
            final=split == "test", frozen=frozen, suites=s["suites"], passed=s["passed"],
            supported=s["supported"], nominal_rate=s["nominal_rate"], perturbed_rate=s["perturbed_rate"],
            robustness_delta=s["robustness_delta"], overall_rate=s["overall_rate"],
            overall_lo=s["overall_lo"], overall_hi=s["overall_hi"],
            infer_ms_mean=s["infer_ms_mean"], infer_ms_p95=s["infer_ms_p95"],
            vram_peak_gib=s["vram_peak_gib"], gpu_s_per_success=s["gpu_s_per_success"],
            cost_per_success_usd=s["cost_per_success_usd"], config_hash=cfg_hash,
            outcome=s["outcome"], records=len(records),
        )

    def shelf_compare(self, benchmark: str, priority: str, threshold: float) -> ShelfCompareResponse:
        """So sánh mọi lượt dev trên một benchmark (Pareto + đề xuất). Chỉ đọc split dev."""
        self._bench_manifest(benchmark, "dev")
        st = self.shelf_status()
        seen: set[str | None] = set()
        rows: list[dict] = []
        for ev in st.evaluated:
            if ev.benchmark != benchmark or ev.split != "dev" or ev.model_id in seen:
                continue
            seen.add(ev.model_id)
            s = self._summary(benchmark, "dev", ev.model_id, threshold)
            if s is None:
                continue
            mtype = None
            if ev.model_id:
                d = self.repository.get_model(ev.model_id)
                mtype = getattr(d.model, "model_type", None) if d else None
            rows.append({
                "label": s.label,
                "model_id": ev.model_id,
                "model_type": mtype,
                "is_baseline": ev.model_id is None,
                "passed": s.passed,
                "supported": s.supported,
                "nominal_rate": s.nominal_rate,
                "perturbed_rate": s.perturbed_rate,
                "robustness_delta": s.robustness_delta,
                "overall_rate": s.overall_rate,
                "overall_lo": s.overall_lo,
                "overall_hi": s.overall_hi,
                "infer_ms_mean": s.infer_ms_mean,
                "infer_ms_p95": s.infer_ms_p95,
                "vram_peak_gib": s.vram_peak_gib,
                "gpu_s_per_success": s.gpu_s_per_success,
                "cost_per_success_usd": s.cost_per_success_usd,
                "config_hash": s.config_hash,
                "outcome": s.outcome,
                "records": s.records,
            })
        compared = se.compare_runs(rows, priority=priority)
        return ShelfCompareResponse(benchmark=benchmark, **compared)

    def shelf_annotations(self, benchmark: str, model_id: str | None, use_agent: bool) -> ShelfAnnotationsResponse:
        """Đọc các rollout thất bại trên split dev, tách pha / sự kiện từ trace và gắn loại lỗi."""
        root = self.paths.require_root()
        _, manifest = self._bench_manifest(benchmark, "dev")
        label = self._shelf_label(model_id)
        res_path = se.results_dir(root, benchmark, "dev") / f"{label}.jsonl"
        records = se.read_jsonl(res_path)
        if not records:
            raise LookupError(f"chưa có lượt Đánh giá (dev) cho '{model_id or 'expert'}' trên {benchmark}")
        by_id = {}
        for r in records:
            if r.get("scenario"):
                by_id[r["scenario"]] = r
        sc_by_id = {sc["id"]: sc for sc in manifest.get("scenarios", []) if sc.get("id")}
        trace_dir = res_path.with_suffix(".traces")
        annotations = []
        for sid, rec in by_id.items():
            if se.eval_success(rec):  # spec 009 FR-S04: một định nghĩa thành công
                continue
            trace_steps = None
            tfile = trace_dir / f"{sid}.json"
            if tfile.is_file():
                try:
                    trace_steps = json.loads(tfile.read_text(encoding="utf-8")).get("steps")
                except (OSError, ValueError):
                    trace_steps = None
            ann = se.annotate_record(rec, sc_by_id.get(sid), trace_steps)
            if use_agent and self._annotator is not None:
                ann = self._annotator(rec, ann)
            annotations.append(ann)
        return ShelfAnnotationsResponse(
            benchmark=benchmark,
            model_id=model_id,
            label=model_id or "expert",
            total_records=len(by_id),
            failed_count=len(annotations),
            failure_counts=se.summarize_failures(annotations),
            annotations=annotations,
        )

    def curate_shelf_failures(self, req: ShelfCurateRequest) -> ShelfCurateResponse:
        """Tính khoảng train từ các kịch bản lỗi đã chọn; nếu `submit=True`, gửi luôn job sinh demo ở dải train."""
        _, manifest = self._bench_manifest(req.benchmark, "dev")
        ranges = se.curate_ranges(manifest, req.scenario_ids)
        job = None
        if req.submit:
            job = self.submit_generate_shelf(
                ShelfGenerateJobRequest(
                    name=req.name,
                    demos=req.demos,
                    seed_range="train",
                    ranges=ranges,
                    preset="curated",
                )
            )
        return ShelfCurateResponse(
            benchmark=req.benchmark,
            selected_count=len(req.scenario_ids),
            ranges=ranges,
            dataset_name=f"franka_shelf_{req.name}",
            job=job,
        )

    def shelf_evals(self, model_id: str | None, threshold: float) -> list[ShelfEvalSummary]:
        """Mọi lượt của một checkpoint (hoặc expert khi model_id rỗng) trên mọi benchmark, dev rồi test."""
        out = []
        for b in se.list_benchmarks(self.paths.require_root()):
            for split in ("dev", "test"):
                if split in b["splits"]:
                    s = self._summary(b["version"], split, model_id, threshold)
                    if s is not None:
                        out.append(s)
        return out

    def shelf_status(self) -> ShelfStatus:
        root = self.paths.require_root()
        benches = self.shelf_benchmarks()
        evaluated, frozen = [], []
        for b in benches:
            frozen += self._freezes(b.version)
            for split in ("dev", "test"):
                for meta in sorted(se.results_dir(root, b.version, split).glob("*.meta.json")):
                    try:
                        m = json.loads(meta.read_text(encoding="utf-8"))
                    except (OSError, ValueError):
                        continue
                    n = len(se.read_jsonl(meta.with_name(meta.name.replace(".meta.json", ".jsonl"))))
                    evaluated.append(ShelfEvaluated(benchmark=b.version, split=split, model_id=m.get("model_id"),
                                                    label=m.get("label", meta.stem), records=n))
        return ShelfStatus(benchmarks=benches, evaluated=evaluated, frozen=frozen)

    def dataset_scope(self, dataset_id: str) -> dict:
        f = self.paths.require_root() / "datasets" / "lerobot" / dataset_id / "meta" / "scope.json"
        if not f.is_file():
            raise LookupError(f"dataset '{dataset_id}' không có độ phủ (meta/scope.json): không sinh từ bước Chuẩn bị")
        data = json.loads(f.read_text(encoding="utf-8"))
        data.pop("per_episode", None)  # danh sách dài; trang chỉ cần tóm tắt
        return data

    # ------------------------------------------------------------------ gộp dataset
    def submit_combine(self, req: CombineJobRequest) -> FlowJobSubmitted:
        py = self._train_python()
        script = self._script("combine_datasets.py")
        root = self.paths.require_root()
        if len(set(req.dataset_ids)) != len(req.dataset_ids):
            raise StudioInvalidError("mỗi dataset chỉ chọn một lần")
        self._no_running("combine", "set", req.name)
        sources, splits, tasks, robots = [], set(), set(), set()
        with self.paths.session() as con:
            for did in req.dataset_ids:
                row = one(con, "SELECT * FROM dataset WHERE id=?", (did,))
                if not row:
                    raise LookupError(f"dataset '{did}' không tồn tại")
                if not (root / row["path"] / "data").exists():
                    raise StudioInvalidError(f"dataset '{did}' trên máy này chỉ có metadata (không có data/video)")
                sources.append(root / row["path"])
                origin = read_origin(root / row["path"]) or {}
                splits.add(origin.get("split", "train"))  # bộ cũ chưa có nhãn: train, như màn Datasets
                if origin.get("task_id") or row["task_id"]:
                    tasks.add(origin.get("task_id") or row["task_id"])
                if row["robot_id"]:
                    robots.add(row["robot_id"])
        # ADR-015: validation để chọn checkpoint, bố cục không có ở bộ nào khác; gộp nó vào train thì mất ý nghĩa đó
        if len(splits) > 1:
            raise StudioInvalidError("không gộp dataset train với dataset validation (validation để chọn checkpoint)")
        if len(robots) > 1:
            raise StudioInvalidError(f"các dataset thuộc nhiều robot: {', '.join(sorted(robots))}")
        if len(tasks) > 1:
            raise StudioInvalidError(f"các dataset thuộc nhiều tác vụ: {', '.join(sorted(tasks))}")
        if req.item_code and tasks and tasks != {"dual_orca_shop"}:
            raise StudioInvalidError("mã món chỉ dùng cho tác vụ shop")
        task_id = next(iter(tasks), None)
        if task_id == SHELF_TASK:
            ds = f"franka_shelf_{req.name}"
        elif task_id in (None, "dual_orca_pick", "dual_orca_shop"):
            ds = f"dual_orca_pick_{req.name}_all"
        else:
            ds = f"{task_id}_{req.name}"
        if (root / "datasets" / "lerobot" / ds).exists():
            raise StudioConflictError(f"dataset {ds} đã có; chọn tên bộ khác (app không ghi đè dữ liệu cũ)")
        out = root / "datasets" / "lerobot" / ds
        cmd = [str(py), "-u", str(script), "--src", *map(str, sources), "--out", str(out), "--repo-id", f"local/{ds}"]
        if req.item_code:
            cmd.append("--item-code")
        result = f"datasets/lerobot/{ds}"
        params = {"set": req.name, "dataset": ds, "sources": list(req.dataset_ids), "item_code": req.item_code,
                  "task_id": tasks.pop() if tasks else ("dual_orca_shop" if req.item_code else ""),
                  "seed_range": splits.pop(), "origin_source": "combine",
                  "result": result, "instance_role": self.device.instance_role}
        jid = self.jobs.submit("combine", req.name, cmd, params, gpu=False)
        return FlowJobSubmitted(id=jid, name=req.name, result=result)

    # ------------------------------------------------------------------ US2 test sim
    def shopkeeper_runs(self) -> list[ShopkeeperRun]:
        return read_shopkeeper_runs(self.paths.require_root())

    def _job_params(self, job_id: int):
        job = self.repository.get_job(job_id)
        if job is None:
            raise LookupError("job not found")
        return job, job.params if isinstance(job.params, dict) else {}

    @staticmethod
    def _case_video(results: Path, case: str, kind: str) -> Path:
        """Nơi `fr2_bundle_job.py` để video của một cảnh (tên như `eval_capture.py`: row_case + safe_name)."""
        name = f"{case}-{kind}" if kind.startswith("chain_") else case
        name = re.sub(r"[^A-Za-z0-9_.-]+", "-", name).strip("-.") or "case"
        return results.with_name(results.name.removesuffix(".jsonl").removesuffix(".episodes") + ".captures") / f"{name}.mp4"

    def job_case_video(self, job_id: int, case: str, kind: str) -> Path | None:
        _, params = self._job_params(job_id)
        names = dict(zip(params.get("kinds") or [], params.get("results") or [], strict=False))
        if not params.get("cases") or kind not in names:
            return None
        video = self._case_video(self.paths.require_root() / names[kind], case, kind)
        return video if video.is_file() else None

    def job_cases(self, job_id: int) -> JobCases:
        """Từng cảnh của job eval bằng bộ case: kết quả đã ghi trong file results, cảnh kế tiếp là cảnh đang chạy."""
        job, params = self._job_params(job_id)
        root = self.paths.require_root()
        doc = self._shop2_case_doc(root / "eval" / str(params.get("cases"))) if params.get("cases") else None
        if doc is None:
            return JobCases(total=0, done=0, success=0, cases=[])
        out = []
        for kind, name in zip(params.get("kinds") or [], params.get("results") or [], strict=False):
            rows = {}
            path = root / name
            for line in path.read_text(encoding="utf-8").splitlines() if path.is_file() else ():
                try:
                    row = json.loads(line)
                except ValueError:
                    continue  # dòng đang ghi dở
                rows[str(row.get("case") or f"seed-{row.get('seed')}")] = row
            for c in doc["cases"]:
                if c.get("kind") != SHOP2_KIND_CASE.get(kind):
                    continue
                cid = str(c.get("id") or c.get("case") or f"seed-{c.get('seed')}")
                row = rows.get(cid)
                if row is None:
                    out.append(JobCase(case=cid, kind=kind, target=c.get("target"), side=c.get("side"), state="waiting"))
                    continue
                valid = bool(row.get("valid", row.get("error") is None))
                errors = [e for e in [row, *(row.get("secondary") or [])] if e.get("fc")]
                failure = "; ".join(f"{pkg.FAILURE_CLASSES.get(e['fc'], e['fc'])} ({e.get('cause') or '?'})" for e in errors)
                out.append(JobCase(
                    case=cid, kind=kind, target=row.get("target") or c.get("target"), side=row.get("side") or c.get("side"),
                    state="done" if valid else "invalid", success=bool(row.get("success")) if valid else None,
                    placed=row.get("placed"), upright=row.get("upright"), clean=row.get("clean"),
                    failure=failure or (None if row.get("success") else row.get("reason")), wall_s=row.get("wall_s"),
                    video=self._case_video(path, cid, kind).is_file()))
        if job.status == "running":
            current = next((c for c in out if c.state == "waiting"), None)
            if current is not None:
                current.state = "running"
        done = [c for c in out if c.state == "done"]
        return JobCases(total=len(out), done=len(done), success=sum(bool(c.success) for c in done), cases=out)

    # ------------------------------------------------------------------ shop2 bằng bundle (GR00T) + bộ case FR2
    def shop2_inputs(self) -> Shop2Inputs:
        """Bundle ZIP U8 (46 chiều) và TwinBelt (49 chiều) trong `<root>/bundles` và bộ case FR2 trong `<root>/eval`, mới nhất trước. ZIP đang
        ghi dở (bước xuất chưa xong) hay không có manifest.json thì bỏ qua."""
        root = self.paths.require_root()
        newest = lambda p: p.stat().st_mtime  # noqa: E731
        bundles = []
        for z in sorted((root / "bundles").glob("*.zip"), key=newest, reverse=True):
            try:
                with zipfile.ZipFile(z) as f:
                    m = json.loads(f.read("manifest.json"))
            except (OSError, KeyError, ValueError, zipfile.BadZipFile):
                continue
            if m.get("state_dim") not in SHOP2_ROBOT_DIM.values() or m.get("action_dim") != m.get("state_dim"):
                continue
            bundles.append(Shop2Bundle(file=z.name, id=str(m.get("id")), version=str(m.get("version")),
                                       family=m.get("family"), training_steps=m.get("training_steps"),
                                       size_bytes=z.stat().st_size))
        cases = []
        for f in sorted((root / "eval").glob("*.json"), key=newest, reverse=True):
            d = self._shop2_case_doc(f)
            if d is None:
                continue
            kinds = Counter(c.get("kind") for c in d["cases"])
            cases.append(Shop2CaseFile(file=f.name, made=d.get("made"), single=kinds["single"], chain=kinds["chain"],
                                       items=list(d.get("items", []))))
        return Shop2Inputs(bundles=bundles, cases=cases, benchmarks=self._shop2_benchmarks(root),
                           jetson_agent=bool(self.device.agent_url))

    @staticmethod
    def _shop2_benchmarks(root: Path) -> list[Shop2Benchmark]:
        out = []
        for m in sorted((root / "benchmarks" / "shop2").glob("*/*/manifest.json")):
            try:
                d = json.loads(m.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            if not isinstance(d, dict) or d.get("schema") != SHOP2_BENCH_SCHEMA or d.get("split") not in ("dev", "test"):
                continue
            suites = d.get("suites") or {}
            out.append(Shop2Benchmark(name=f"{m.parent.parent.name}/{m.parent.name}", version=m.parent.parent.name,
                                      split=d["split"], made=d.get("made"), items=list(d.get("items", [])),
                                      suites={s: int(v.get("scenes", 0)) for s, v in suites.items()},
                                      about={s: str(v.get("about", "")) for s, v in suites.items()}))
        return out

    def shop2_bench_runs(self) -> list[Shop2BenchRun]:
        return read_bench_runs(self.paths.require_root())

    @staticmethod
    def _shop2_eval_flags(req: Shop2EvalOptions) -> tuple[list[str], str]:
        """(cờ cho fr2_bundle_job.py, đuôi tên lượt). Chọn đủ mọi tiêu chí làm chính = cách chấm chuẩn, không cờ, không đuôi.
        Bộ tiêu chí khác có tên lượt riêng: không trộn với kết quả đã chấm theo cách khác."""
        capture = req.capture or "head"
        flags = [] if capture == "off" else ["--capture", capture]
        order = get_args(Shop2Criterion)
        main = [c for c in order if c in (req.main_criteria or order)]
        extra = [c for c in order if c in (req.extra_criteria or [])]
        if len(main) == len(order):
            return flags, ""
        return (flags + ["--main-criteria", ",".join(main), "--extra-criteria", ",".join(extra)],
                "-main-" + "-".join(main) + ("-extra-" + "-".join(extra) if extra else ""))

    def submit_shop2_bench(self, req: Shop2BenchJobRequest) -> FlowJobSubmitted:
        """Bundle trên các suite đã chọn của benchmark shop2: máy này (bundle server ONNX) hoặc Jetson (đưa ZIP lên qua
        API upload, không SSH; không phải cổng 2 nên không chờ FR2)."""
        root = self.paths.require_root()
        zpath = root / "bundles" / req.bundle
        if not zpath.is_file():
            raise StudioInvalidError(f"không có bundle {req.bundle} trong bundles/")
        try:
            with zipfile.ZipFile(zpath) as f:
                manifest = json.loads(f.read("manifest.json"))
        except (OSError, KeyError, ValueError, zipfile.BadZipFile) as e:
            raise StudioInvalidError(f"{req.bundle}: không đọc được manifest.json ({type(e).__name__})") from e
        if manifest.get("state_dim") != 46 or manifest.get("action_dim") != 46:
            raise StudioInvalidError("benchmark shop2 cần bundle U8 với state/action 46 chiều")
        bench = next((b for b in self._shop2_benchmarks(root) if b.name == req.benchmark), None)
        if bench is None:
            raise StudioInvalidError(f"không có benchmark {req.benchmark} trong benchmarks/shop2")
        missing = [s for s in req.suites if not bench.suites.get(s)]
        if missing:
            raise StudioInvalidError(f"benchmark {req.benchmark} không có cảnh cho suite: {', '.join(missing)}")
        jetson = req.where == "jetson"
        if jetson and not self.device.agent_url:
            raise StudioInvalidError("máy này chưa cấu hình STUDIO_JETSON_AGENT_URL (API của Jetson)")
        bdir = root / "benchmarks" / "shop2" / req.benchmark
        flags, suffix = self._shop2_eval_flags(req)
        label = req.label or SAFE.sub("-", f"{manifest.get('id')}-{manifest.get('version')}-"
                                           f"{req.benchmark.replace('/', '-')}-{req.where}{suffix}").strip("-")[:160]
        kind = "gate2" if jetson else "simtest"
        self._no_running(kind, "label", label)
        py, isaac = self._train_python(), self._isaac()
        run = [str(py), "-u", str(self._script("fr2_bundle_job.py")), "--bundle", str(zpath), "--bench", str(bdir),
               "--bench-suites", ",".join(req.suites), "--bench-items", ",".join(req.items),
               "--bench-arms", ",".join(req.arms), "--bench-limit", str(req.limit_per_suite), "--label", label,
               "--data-root", str(root), "--isaac-python", str(isaac), "--policy-python", str(py),
               "--sim-script", str(self._script("shop2_sim.py")), *flags]
        result = f"results/shop2_bench_{label}.jsonl"
        params = {"label": label, "run": label, "task_id": "shop2", "bundle": zpath.name,
                  "bundle_id": manifest.get("id"), "bundle_version": manifest.get("version"),
                  "benchmark": req.benchmark, "suites": list(req.suites), "items": list(req.items),
                  "arms": list(req.arms), "limit_per_suite": req.limit_per_suite, "where": req.where,
                  "results": [result], "result": result, "report": result.replace(".jsonl", ".md"),
                  "instance_role": self.device.instance_role}
        if not jetson:
            jid = self.jobs.submit("simtest", f"shop2_bench_{label}", run, params, gpu=True)
            return FlowJobSubmitted(id=jid, name=f"shop2_bench_{label}", result=result)
        d = self.device
        work = root / "logs" / "studio" / "gate2" / f"bench_{label}_{time.strftime('%Y%m%d-%H%M%S')}"
        work.mkdir(parents=True, exist_ok=False)
        steps = [{"name": f"đưa {zpath.name} lên Jetson (API upload)", "cwd": str(self.scripts), "env": {},
                  "cmd": [str(py), "-u", str(self._script("jetson_upload_bundle.py")), "--bundle", str(zpath),
                          "--agent-url", d.agent_url]},
                 {"name": "benchmark: sim trên máy này, model trên Jetson", "cwd": str(self.scripts),
                  "env": self._ros_env(isaac, d.ros_distro), "cmd": run + ["--agent-url", d.agent_url]}]
        plan = {"steps": steps, "status": str(work / "status.json")}
        (work / "plan.json").write_text(json.dumps(plan, ensure_ascii=False, indent=1), encoding="utf-8")
        params.update({"deploy": "API upload của Jetson", "device": d.device_label,
                       "status": str((work / "status.json").relative_to(root)).replace("\\", "/")})
        jid = self.jobs.submit("gate2", f"shop2_bench_{label}",
                               [sys.executable, str(FLOW_RUNNER), "--plan", str(work / "plan.json")], params, gpu=True)
        return FlowJobSubmitted(id=jid, name=f"shop2_bench_{label}", result=result)

    @staticmethod
    def _shop2_case_doc(path: Path) -> dict | None:
        try:
            d = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        ok = isinstance(d, dict) and d.get("schema") == SHOP2_CASES_SCHEMA and isinstance(d.get("cases"), list)
        return d if ok else None

    def _shop2_bundle_run(self, bundle: str | None, cases: str | None, kinds: list[str],
                          label: str | None) -> tuple[Path, Path, dict, str]:
        """(ZIP, bộ case, manifest, tên lượt) đã kiểm: tên file nằm trong root (pattern của request không cho '/'),
        bundle đúng số chiều của robot trong bộ case, mỗi loại lượt có case của nó."""
        if not bundle or not cases:
            raise StudioInvalidError("FR2 bằng bundle cần cả bundle (ZIP) và bộ case")
        root = self.paths.require_root()
        zpath, cpath = root / "bundles" / bundle, root / "eval" / cases
        if not zpath.is_file():
            raise StudioInvalidError(f"không có bundle {bundle} trong bundles/")
        try:
            with zipfile.ZipFile(zpath) as f:
                manifest = json.loads(f.read("manifest.json"))
        except (OSError, KeyError, ValueError, zipfile.BadZipFile) as e:
            raise StudioInvalidError(f"{bundle}: không đọc được manifest.json ({type(e).__name__})") from e
        doc = self._shop2_case_doc(cpath)
        if doc is None:
            raise StudioInvalidError(f"{cases}: không phải bộ case FR2 ({SHOP2_CASES_SCHEMA}) trong eval/")
        robot = doc.get("robot", "u8")
        dim = SHOP2_ROBOT_DIM.get(robot)
        if dim is None or manifest.get("state_dim") != dim or manifest.get("action_dim") != dim:
            raise StudioInvalidError(f"bộ case {cases} của robot {robot} cần bundle với state/action {dim} chiều, "
                                     f"{bundle} có {manifest.get('state_dim')}")
        have = {c.get("kind") for c in doc["cases"]}
        missing = [k for k in kinds if SHOP2_KIND_CASE[k] not in have]
        if missing:
            raise StudioInvalidError(f"bộ case {cases} không có case cho: {', '.join(missing)}")
        name = label or SAFE.sub("-", f"{manifest.get('id')}-{manifest.get('version')}-{cpath.stem}").strip("-")[:120]
        return zpath, cpath, manifest, name

    def _submit_shopkeeper_bundle(self, req: SimTestJobRequest) -> FlowJobSubmitted:
        """FR2 của bundle trên máy này: `fr2_bundle_job.py` mở bundle server ONNX và chạy sim trên bộ case."""
        if req.model_id or req.routes or req.temporal_ensemble or req.max_fails is not None:
            raise StudioInvalidError("FR2 bằng bundle: chỉ chọn bundle và bộ case (không model_id / routes)")
        zpath, cpath, manifest, label = self._shop2_bundle_run(req.bundle, req.cases, list(req.kinds), req.label)
        flags, suffix = self._shop2_eval_flags(req)
        if self._shop2_case_doc(cpath).get("robot") == "twinbelt" and suffix:
            raise StudioInvalidError("bộ cảnh TwinBelt có sẵn tiêu chí chấm (chính: gắp đúng món; phụ: đặt đứng trên quầy, không "
                                     "đụng món khác): để mọi tiêu chí là chính như mặc định")
        label = req.label or label + suffix
        py, isaac = self._train_python(), self._isaac()
        self._no_running("simtest", "label", label)
        root = self.paths.require_root()
        cmd = [str(py), "-u", str(self._script("fr2_bundle_job.py")), "--bundle", str(zpath), "--cases", str(cpath),
               "--kinds", ",".join(req.kinds), "--label", label, "--data-root", str(root), "--isaac-python", str(isaac),
               "--policy-python", str(py), "--sim-script", str(self._script("shop2_sim.py")), *flags]
        results = [f"logs/eval_simtest_shop2_{label}_{k}.episodes.jsonl" for k in req.kinds]
        params = {"tag": f"simtest_shop2_{label}", "label": label, "task_id": "shop2", "bundle": zpath.name,
                  "bundle_id": manifest.get("id"), "bundle_version": manifest.get("version"), "cases": cpath.name,
                  "kinds": list(req.kinds), "results": results, "result": results[0],
                  "instance_role": self.device.instance_role}
        jid = self.jobs.submit("simtest", f"simtest_shop2_{label}", cmd, params, gpu=True)
        return FlowJobSubmitted(id=jid, name=f"simtest_shop2_{label}", result=results[0])

    def _submit_shopkeeper_gate2(self, req: Gate2JobRequest) -> FlowJobSubmitted:
        """Cổng 2 của bundle: đưa ZIP lên Jetson qua API upload (`jetson_upload_bundle.py`, không SSH), rồi sim trên máy
        này chạy bộ case với model trên Jetson (ROS 2)."""
        d = self.device
        if not d.agent_url:
            raise StudioInvalidError("bỏ qua: máy này chưa cấu hình STUDIO_JETSON_AGENT_URL (API của Jetson, "
                                     "http://<jetson>:3000/backend/api/vla)")
        if req.model_id or req.routes:
            raise StudioInvalidError("cổng 2 bằng bundle: chỉ chọn bundle và bộ case (không model_id / routes)")
        zpath, cpath, manifest, label = self._shop2_bundle_run(req.bundle, req.cases, list(req.kinds), req.label)
        self._shop2_fr2_passed(cpath, label)
        py, isaac = self._train_python(), self._isaac()
        self._no_running("gate2", "label", label)
        root = self.paths.require_root()
        work = root / "logs" / "studio" / "gate2" / f"{label}_{time.strftime('%Y%m%d-%H%M%S')}"
        work.mkdir(parents=True, exist_ok=False)
        steps = [{"name": f"đưa {zpath.name} lên Jetson (API upload)", "cwd": str(self.scripts), "env": {},
                  "cmd": [str(py), "-u", str(self._script("jetson_upload_bundle.py")), "--bundle", str(zpath),
                          "--agent-url", d.agent_url]},
                 {"name": "sim trên máy này, model trên Jetson", "cwd": str(self.scripts), "env": self._ros_env(isaac, d.ros_distro),
                  "cmd": [str(py), "-u", str(self._script("fr2_bundle_job.py")), "--bundle", str(zpath),
                          "--cases", str(cpath), "--kinds", ",".join(req.kinds), "--label", label,
                          "--data-root", str(root), "--isaac-python", str(isaac),
                          "--sim-script", str(self._script("shop2_sim.py")), "--capture", "head",
                          "--policy-python", str(py), "--agent-url", d.agent_url]}]
        plan = {"steps": steps, "status": str(work / "status.json")}
        (work / "plan.json").write_text(json.dumps(plan, ensure_ascii=False, indent=1), encoding="utf-8")
        results = [f"results/jetson_eval_groot_shop2_{label}_{k}.jsonl" for k in req.kinds]
        params = {"label": label, "run": label, "task_id": "shop2", "bundle": zpath.name,
                  "bundle_id": manifest.get("id"), "bundle_version": manifest.get("version"), "cases": cpath.name,
                  "kinds": list(req.kinds), "deploy": "API upload của Jetson", "device": d.device_label,
                  "results": results, "result": results[0],
                  "status": str((work / "status.json").relative_to(root)).replace("\\", "/"),
                  "instance_role": d.instance_role}
        jid = self.jobs.submit("gate2", label, [sys.executable, str(FLOW_RUNNER), "--plan", str(work / "plan.json")],
                               params, gpu=True)
        return FlowJobSubmitted(id=jid, name=label, result=results[0])

    def _shop2_fr2_passed(self, cpath: Path, label: str) -> None:
        """Cổng 2 sau FR2: lượt `single` của cùng bundle + bộ case (cùng tên lượt) đã chạy hết các case, đều hợp lệ, và
        đạt ≥ SHOP2_FR2_MIN. Chưa thì 409 kèm số liệu."""
        root = self.paths.require_root()
        want = {c["id"] for c in (self._shop2_case_doc(cpath) or {"cases": []})["cases"] if c.get("kind") == "single"}
        res = root / "logs" / f"eval_simtest_shop2_{label}_single.episodes.jsonl"
        rows = {}
        if res.is_file():
            for line in res.read_text(encoding="utf-8", errors="replace").splitlines():
                try:
                    r = json.loads(line)
                    rows[r["case"]] = r
                except (ValueError, KeyError, TypeError):
                    continue
        # chỉ tính lượt chấm đủ mọi tiêu chí: bỏ bớt tiêu chí chính không được làm cổng này dễ hơn
        full = set(get_args(Shop2Criterion))
        done = [rows[c] for c in want if c in rows
                and set((rows[c].get("criteria") or {"main": full})["main"]) == full]
        valid = [r for r in done if r.get("valid")]
        wins = sum(bool(r.get("success")) for r in valid)
        if len(done) < len(want) or not valid or wins / len(valid) < SHOP2_FR2_MIN:
            raise StudioConflictError(
                f"FR2 chưa đạt nên chưa chạy cổng 2: lượt single của '{label}' có {len(done)}/{len(want)} case, "
                f"{wins}/{len(valid)} đạt (cần ≥ {SHOP2_FR2_MIN:.0%}). Chạy FR2 bằng bundle với cùng bundle và bộ case trước")

    @staticmethod
    def _ros_env(isaac: Path, distro: str = "jazzy") -> dict:
        """Môi trường ROS 2 của Isaac cho sim nói chuyện với Jetson (như bước sim của cổng 2)."""
        ros = isaac.parent / "exts" / "isaacsim.ros2.core" / distro
        return {"ROS_DISTRO": distro, "PATH": ["prepend", str(ros / "lib")],
                "PYTHONPATH": ["prepend", str(ros / "rclpy")], "ROS_DOMAIN_ID": "0",
                "ROS_LOCALHOST_ONLY": "0", "ROS_AUTOMATIC_DISCOVERY_RANGE": "SUBNET",
                "RMW_IMPLEMENTATION": "rmw_fastrtps_cpp"}

    def submit_simtest(self, req: SimTestJobRequest) -> FlowJobSubmitted:
        if req.task_id == "shop2" and req.bundle:
            return self._submit_shopkeeper_bundle(req)
        if req.bundle or req.cases:
            raise StudioInvalidError("bundle và bộ case chỉ dùng cho task shop2")
        if req.task_id == "shop2":
            return self._submit_shopkeeper_fr2(req)
        py = self._train_python()
        self._isaac()
        harness = self._script("eval_harness.py")
        sim = self._sim(req.task_id)
        models = self._models(req.task_id, req.model_id, req.routes)
        root = self.paths.require_root()
        label = self._label(models, req.label)
        item_code = self._item_code(root, models)
        te = req.temporal_ensemble
        if te > 0 and len(models) == 1:
            raise StudioInvalidError("làm mượt (temporal ensembling) hiện chỉ có khi chạy qua coordinator của tác vụ shop")
        exec_steps = 1 if te > 0 else EXEC_STEPS
        tag = f"simtest_{label}_{req.episodes}_{time.strftime('%Y%m%d-%H%M%S')}"
        if len(models) == 1:
            ckpt = str(root / models[0][1].path)
            server = ["--checkpoint", ckpt]
        else:
            router = self._script("shop_router_server.py")
            route = " ".join(f"{item}={root / m.path}" for item, m in models)
            extra = (f" --temporal-ensemble {te:g}" if te > 0 else "") + (" --item-onehot" if item_code else "")
            server = ["--checkpoint", label, "--server-script", str(router), "--server-args", f"--route {route}{extra}"]
        cmd = [str(py), "-u", str(harness), *server, "--sim-script", str(sim), "--episodes", str(req.episodes),
               "--seed", str(self.test_seed), "--exec-steps", str(exec_steps),
               "--episode-seconds", str(EPISODE_SECONDS[req.task_id]), "--tag", tag, "--data-root", str(root)]
        if req.max_fails is not None:
            if req.max_fails >= req.episodes:
                raise StudioInvalidError("max_fails phải nhỏ hơn số episode")
            cmd += ["--max-fails", str(req.max_fails)]
        result = f"results/{tag}.json"
        params = {"tag": tag, "task_id": req.task_id, "label": label, "episodes": req.episodes,
                  "models": {item or "model": m.id for item, m in models}, "result": result,
                  "temporal_ensemble": te, "exec_steps": exec_steps, "item_code": item_code,
                  "instance_role": self.device.instance_role, "test_seeds": self.test_seeds,
                  "seed_first": self.test_seed, "max_fails": req.max_fails}
        jid = self.jobs.submit("simtest", tag, cmd, params, gpu=True)
        return FlowJobSubmitted(id=jid, name=tag, result=result)

    def _submit_shopkeeper_fr2(self, req: SimTestJobRequest) -> FlowJobSubmitted:
        if not req.model_id or req.routes or req.temporal_ensemble or req.max_fails is not None:
            raise StudioInvalidError("FR2 Shopkeeper dùng một checkpoint và chạy hết các seed")
        detail = self.repository.get_model(req.model_id)
        if detail is None:
            raise LookupError(f"model '{req.model_id}' không tồn tại")
        model = detail.model
        if not model.path or model.state_dim != 46 or model.action_dim != 46:
            raise StudioInvalidError("FR2 Shopkeeper cần checkpoint U8 với state/action 46 chiều")
        root = self.paths.require_root()
        checkpoint = (root / model.path).resolve()
        if not checkpoint.is_relative_to(root.resolve()) or not checkpoint.is_dir():
            raise StudioInvalidError("Checkpoint U8 chưa có trên máy này")
        if not (checkpoint / "model.safetensors").is_file():
            raise StudioInvalidError("FR2 cục bộ cần checkpoint LeRobot; GR00T native/Jetson bundle dùng runner riêng")
        self._check_gate1(req.model_id)
        py, isaac = self._train_python(), self._isaac()
        self._no_running("simtest", "model_id", model.id)
        tag = f"simtest_shop2_{self._label([(None, model)], req.label)}_{time.time_ns()}"
        result = f"results/{tag}.json"
        cmd = [str(py), "-u", str(self._script("eval_harness.py")), "--checkpoint", str(checkpoint),
               "--sim-script", str(self._script("shop2_sim.py")), "--isaac-python", str(isaac),
               "--policy-python", str(py),
               "--episodes", str(req.episodes), "--seed", str(self.test_seed), "--exec-steps", "16",
               "--episode-seconds", "36", "--tag", tag, "--data-root", str(root),
               "--counter-top", "1.10", "--layout", "half"]
        params = {"tag": tag, "task_id": "shop2", "model_id": model.id, "models": {"model": model.id},
                  "episodes": req.episodes, "result": result, "seed_first": self.test_seed}
        jid = self.jobs.submit("simtest", tag, cmd, params, gpu=True)
        return FlowJobSubmitted(id=jid, name=tag, result=result)

    # ------------------------------------------------------------------ cổng 1 · so bản nén với bản gốc
    def submit_deploy_build(self, model_id: str) -> FlowJobSubmitted:
        """Job CPU (~20 giây cho ACT): xuất bản triển khai vào thư mục tạm, so ONNX với PyTorch, ghi kết quả cho cổng 1
        (`deploy_build_check.py`). Không deploy, không giữ bundle."""
        py = self._train_python()
        script = self._script("deploy_build_check.py")
        d = self.repository.get_model(model_id)
        if d is None:
            raise LookupError(f"model '{model_id}' không tồn tại")
        m = d.model
        if not m.path:
            raise StudioInvalidError(f"model '{model_id}' không có checkpoint trên máy này")
        if not m.robot_id:
            raise StudioInvalidError(f"model '{model_id}' chưa gắn robot nên không biết xuất theo robot nào")
        family = (m.model_type or "act").lower()
        if family not in ("act", "smolvla"):
            raise StudioInvalidError(f"bước xuất bản triển khai chỉ hỗ trợ ACT và SmolVLA, model này là {family}")
        self._no_running("deploy_build", "model_id", model_id)
        root = self.paths.require_root()
        out = deploy_build_result(root, model_id)
        cmd = [str(py), "-u", str(script), "--checkpoint", str(root / m.path), "--family", family,
               "--robot-id", m.robot_id, "--out", str(out)]
        result = str(out.relative_to(root)).replace("\\", "/")
        params = {"model_id": model_id, "result": result, "instance_role": self.device.instance_role}
        jid = self.jobs.submit("deploy_build", model_id, cmd, params, gpu=False)
        return FlowJobSubmitted(id=jid, name=model_id, result=result)

    # ------------------------------------------------------------------ US3 cổng 2
    def submit_gate2(self, req: Gate2JobRequest) -> FlowJobSubmitted:
        if req.task_id == "shop2":
            return self._submit_shopkeeper_gate2(req)
        if req.bundle or req.cases:
            raise StudioInvalidError("bundle và bộ case chỉ dùng cho task shop2")
        d = self.device
        if not d.configured:
            raise StudioInvalidError("bỏ qua: máy này không có thiết bị (chưa cấu hình STUDIO_JETSON_HOST / "
                                     "STUDIO_JETSON_AGENT_URL). Kiểm tra trên thiết bị chạy trên server của lab có Jetson")
        py = self._train_python()
        isaac = self._isaac()
        export, deploy = self._script("export_bundle.py"), self._script("deploy_jetson.py")
        sim = self._sim(req.task_id)
        models = self._models(req.task_id, req.model_id, req.routes)
        root = self.paths.require_root()
        label = self._label(models, req.label)
        if self._item_code(root, models):
            raise StudioInvalidError("model dùng mã món chưa chạy được trên Jetson (backend Jetson chưa thêm mã món vào "
                                     "state); dùng test sim")
        families = {(m.model_type or "act").lower() for _, m in models}
        if not families <= {"act", "smolvla"}:
            raise StudioInvalidError("kiểm tra trên thiết bị chỉ hỗ trợ ACT và SmolVLA (chưa xuất được TurboVLA cho Jetson)")
        self._no_running("gate2", "label", label)
        day = time.strftime("%Y%m%d")
        version = f"web-{time.strftime('%Y%m%d-%H%M%S')}"
        device_tag = SAFE.sub("-", (d.device_label or "jetson").lower()).strip("-")[:40]
        run = f"{label}__{device_tag}__{day}"
        out_dir = root / "results" / "gate2"
        work = root / "logs" / "studio" / "gate2" / f"{run}_{time.strftime('%H%M%S')}"
        work.mkdir(parents=True, exist_ok=False)
        steps, plan_models = [], []
        for item, m in models:
            family = (m.model_type or "act").lower()
            profile = SAFE.sub("-", m.run_id or m.id)[:100].strip("-")  # một profile mỗi run; version mới nhất thắng
            bundle = root / "bundles" / f"{profile}_{version}.zip"
            steps.append({"name": f"export {profile}", "cwd": str(self.scripts.parent), "env": {},
                          "cmd": [str(py), "-u", str(export), "--checkpoint", str(root / m.path), "--family", family,
                                  "--robot-id", TASKS[req.task_id]["robot_id"], "--id", profile, "--version", version,
                                  "--out", str(bundle), "--exec-steps", str(EXEC_STEPS)]})
            ssh = ["--host", d.host] + (["--user", d.user] if d.user else []) + (
                ["--identity-file", d.identity_file] if d.identity_file else [])
            # --force: deploy để đánh giá (chưa có báo cáo cổng 2 vì job này tạo ra nó); chỉ namespace sim (kế hoạch 4h)
            steps.append({"name": f"deploy {profile} (để đánh giá)", "cwd": str(self.scripts.parent), "env": {},
                          "cmd": [str(py), "-u", str(deploy), "--bundle", str(bundle), *ssh, "--force"]})
            plan_models.append({"model_id": m.id, "profile": profile, "item": item, "bundle": str(bundle)})
        episodes = work / "episodes.jsonl"
        agent = (["--agent-route", " ".join(f"{p['item']}={p['profile']}" for p in plan_models)]
                 if len(plan_models) > 1 else ["--agent-profile", plan_models[0]["profile"]])
        ros = isaac.parent / "exts" / "isaacsim.ros2.core" / d.ros_distro
        steps.append({"name": "sim trên máy này, model trên Jetson", "cwd": str(self.scripts.parent),
                      "env": {"ROS_DISTRO": d.ros_distro, "PATH": ["prepend", str(ros / "lib")],
                              "PYTHONPATH": ["prepend", str(ros / "rclpy")], "ROS_DOMAIN_ID": "0",
                              "ROS_LOCALHOST_ONLY": "0", "ROS_AUTOMATIC_DISCOVERY_RANGE": "SUBNET",
                              "RMW_IMPLEMENTATION": "rmw_fastrtps_cpp"},
                      "cmd": [str(isaac), str(sim), "--headless", "--agent-url", d.agent_url, "--agent-version", version,
                              *agent, "--episodes", str(req.episodes), "--seed", str(self.test_seed),
                              "--exec-steps", str(EXEC_STEPS), "--episode-seconds", str(EPISODE_SECONDS[req.task_id]),
                              "--results-json", str(episodes)]})
        report_plan = {"episodes": str(episodes), "out_dir": str(out_dir), "run": run, "version": version,
                       "models": plan_models, "device_label": d.device_label, "sim_host": socket.gethostname(),
                       "operator": "web", "since": time.strftime("%Y-%m-%d %H:%M:%S"),
                       "instance_role": d.instance_role,
                       "ssh": {"host": d.host, "user": d.user, "identity_file": d.identity_file}}
        (work / "report.json").write_text(json.dumps(report_plan, ensure_ascii=False, indent=1), encoding="utf-8")
        steps.append({"name": "ghi kết quả kiểm tra trên thiết bị", "cwd": str(HERE.parents[1]), "env": {},
                      "cmd": [sys.executable, str(GATE2_REPORT), "--plan", str(work / "report.json")]})
        plan = {"steps": steps, "status": str(work / "status.json")}
        (work / "plan.json").write_text(json.dumps(plan, ensure_ascii=False, indent=1), encoding="utf-8")
        cmd = [sys.executable, str(FLOW_RUNNER), "--plan", str(work / "plan.json")]
        result = f"results/gate2/{run}.json" if len(plan_models) == 1 else f"results/gate2/{run}__<món>.json"
        params = {"label": label, "run": run, "version": version, "task_id": req.task_id, "episodes": req.episodes,
                  "models": {p["item"] or "model": p["model_id"] for p in plan_models},
                  "deploy": "để đánh giá (namespace sim)", "device": d.device_label, "result": result,
                  "status": str((work / "status.json").relative_to(root)).replace("\\", "/"),
                  "instance_role": d.instance_role, "test_seeds": self.test_seeds}
        jid = self.jobs.submit("gate2", run, cmd, params, gpu=True)
        return FlowJobSubmitted(id=jid, name=run, result=result)

    # ------------------------------------------------------------------ US5 thiết bị
    def device_status(self, probe: bool = False) -> DeviceStatus:
        d = self.device
        can_sim = bool(self.isaac_python and self.isaac_python.is_file() and self.paths.train_python
                       and self.paths.train_python.is_file())
        st = DeviceStatus(instance_role=d.instance_role, jetson_configured=d.configured, device_label=d.device_label,
                          can_generate=can_sim, can_simtest=can_sim)
        if not d.configured:
            st.detail = "Máy này không cấu hình Jetson: kiểm tra trên thiết bị sẽ hiện 'bỏ qua'"
            return st
        if probe:
            try:
                models = self._http_get(d.agent_url.rstrip("/") + "/models")
                st.reachable = True
                st.models = [f"{m.get('id')}/{m.get('version')}" for m in models if isinstance(m, dict)]
            except (OSError, URLError, ValueError) as exc:
                st.reachable, st.detail = False, f"Không kết nối được backend Jetson: {type(exc).__name__}"
        return st


def _http_get_json(url: str):
    with urlopen(url, timeout=5) as r:  # noqa: S310 - URL từ cấu hình của máy chủ, không từ người dùng
        return json.loads(r.read().decode("utf-8"))

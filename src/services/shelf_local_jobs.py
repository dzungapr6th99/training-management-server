"""Job và file của tác vụ shelfpicking_local_data (spec 008): kịch bản, screening, chạy thêm, sinh dataset, kết quả gộp.

Dùng lại hàng đợi job chung và các kiểm tra môi trường / cổng 1 của `FlowJobService` (không sửa nó): mọi job đi qua
`StudioJobs.submit` (một job GPU một lúc). File nằm dưới `STUDIO_DATA_ROOT`:

    benchmarks/shelfpicking_local_data/<version>/<split>/manifest.json, scenes/<suite>.jsonl
    results/shelfpicking_local_data/<version>/<split>/<label>/runs/<run_id>.json (+ .jsonl, + .used.json)

Trạng thái một lượt đọc từ bảng `job` khi liệt kê (chỉ đọc), không cần móc vào `StudioJobs`.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import random
import re
import socket
import sys
import threading
import time
import uuid
from pathlib import Path
from typing import Any

from src.models.flow import FlowJobSubmitted
from src.models.shelf_local import (
    BusinessMetrics,
    ClassCounts,
    CompareRow,
    FailedTrial,
    FilterPreview,
    FilterPreviewRequest,
    ImproveRanges,
    ImproveRangesRequest,
    PooledSuiteResult,
    RegressionRow,
    RetrainPlan,
    RetrainProposal,
    RetrainRequest,
    ShelfLocalBenchmark,
    ShelfLocalBenchmarkRequest,
    ShelfLocalCompare,
    ShelfLocalDatasetRequest,
    ShelfLocalExtendRequest,
    ShelfLocalFailures,
    ShelfLocalFinalTest,
    ShelfLocalFinalTestRequest,
    ShelfLocalGenerateRequest,
    ShelfLocalMedia,
    ShelfLocalMediaItem,
    ShelfLocalPool,
    ShelfLocalPoolRequest,
    ShelfLocalRegression,
    ShelfLocalRescoreRequest,
    ShelfLocalResult,
    ShelfLocalRun,
    ShelfLocalScreeningRequest,
    ShelfLocalTrainJobRequest,
    ShelfLocalTrainRequest,
)
from src.models.training import StudioConflictError, StudioInvalidError, StudioUnavailableError
from src.services import shelf_local as sl
from src.services.shelf_scope import APPLIED, check_ranges
from src.services.studio_db import one
from src.services.studio_jobs import holdout_episodes

log = logging.getLogger(__name__)
JOB_TYPE = "shelflocal"
SIM_SCRIPT = "shelf_local_sim.py"
EVAL_SCRIPT = "shelf_local_eval.py"
PIPELINE_SCRIPT = "shelf_local_pipeline.py"
SELECT_SCRIPT = "shelf_local_select.py"
POOL_DS = "shelf_local_pool"
BASELINE_MODELS = ("classic_bt", "hybrid_bt")
SUPPORTED = ("E01", "E02", "E04", "E07", "E08", "E09", "C1", "C2")  # SUITE_VARY của shelf_local_sim.py
GEN_BLOCK = 5000
# Video eval lấy mẫu (scripts/shelf_local_video.py, cùng số): mỗi khóa gộp giữ tối đa MEDIA_PER_CLASS video mỗi (suite, lớp
# lỗi) và MEDIA_PER_SUCCESS mỗi (suite, thành công), luôn giữ lượt xô / lấy nhầm / làm rơi vật; ảnh tóm tắt cho mọi lượt.
# STUDIO_SHELF_VIDEO=0 tắt hẳn.
MEDIA_PER_CLASS = 2
MEDIA_PER_SUCCESS = 1
MEDIA_NAME = re.compile(r"^[A-Za-z0-9_.-]+\.(mp4|jpg)$")
GEN_SLOTS = {"train": range(0, 40000, GEN_BLOCK), "validation": range(50000, 90000, GEN_BLOCK)}
SECONDS_PER_TRIAL = 30.0  # đo 30/11 – 01/12 trên sim shelf (RTX 4050 / 3060)
ROUND_SIZE = 10  # spec 009 FR-E04: số trial mỗi vòng trước khi xét dừng sớm
RESCORE_SCRIPT = "shelf_local_rescore.py"
# Jetson Check: bundle Franka cho robot-agent trên Jetson (robot thứ hai qua VLA_EXTRA_ROBOTS=franka_fr3=/franka_sim)
FRANKA_ROBOT = "franka_fr3"
# Bản kéo từ HF robot-assets nằm ở design/ của data root; robot-resource/ cạnh code chỉ còn là chỗ dự phòng (không trong git).
FRANKA_EMBODIMENT = Path(__file__).resolve().parents[2] / "robot-resource" / "franka_fr3" / "embodiment.yaml"
JETSON_FAMILIES = ("act", "smolvla", "turbovla")
# Runtime ghi vào manifest của bundle (robot-agent đọc `provider`): SmolVLA build TensorRT hết RAM trên Orin; TurboVLA
# build lại engine mỗi độ dài câu lệnh mới (~1 phút) nên exporter của nó mặc định CUDA; ACT để robot-agent chọn (TensorRT).
JETSON_PROVIDER = {"smolvla": ["--provider", "cuda"]}
JETSON_NAMESPACE = "franka_sim"


VAL_MIN_SHARE = 0.10  # validation (val loss) tối thiểu so với số episode train, dưới mức này thì cảnh báo
# Dev: hết bố cục chưa dùng thì dùng lại bố cục cũ với DR mới cách mọi lượt trước của nó ít nhất `min_dr_delta`
# (bố cục mới vẫn được ưu tiên). Final Test không dùng lại: mỗi bố cục test một lần.
DR_RESAMPLE = ("screening", "extend")
FINAL_TRIALS = 20  # spec 009: trial mỗi suite ở mỗi phần của Final Test (giới hạn theo số bố cục hợp)
PHASE_TASKS = ("franka_shelf_pick", "shelfpicking_local_data")  # tay Franka: lệnh kẹp ở action[7]


def phase_capable(dataset_id: str) -> bool:
    """Dataset tách khâu được (lấy mẫu theo khâu, dải thời gian expert): dữ liệu tay Franka của hai tác vụ lấy hàng."""
    from src.services.studio_registry import task_for_dataset

    return task_for_dataset(dataset_id) in PHASE_TASKS


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            out.append(json.loads(line))
        except ValueError:
            continue  # dòng đang ghi dở
    return out


class _Regression:
    """Bảng điểm checkpoint mới so với checkpoint cũ (spec 008, US8): chỉ so số, mỗi suite chênh bao nhiêu điểm SR."""

    def _scenarios(self, version: str, split: str, label: str) -> set[str]:
        return {t["scenario"] for r in self._runs(version, split, label) if r.get("status") != "failed"
                for t in self._trials(version, split, label, r["run_id"]) if t.get("scenario")}

    def _train_job_params(self, model_id: str) -> dict[str, Any]:
        with self.paths.session() as con:
            row = one(con, "SELECT params FROM job WHERE type='train' AND json_extract(params, '$.run')=? "
                           "ORDER BY id DESC LIMIT 1", (model_id.split("/")[0],))
        return json.loads((row or {}).get("params") or "{}")

    def _train_ranges(self, model_id: str | None) -> dict | None:
        """Khoảng huấn luyện của checkpoint: bộ lọc DR lúc gửi train (bước Huấn luyện) nếu có, không thì khoảng ghi
        trong dataset (`meta/scope.json`, như `FlowJobService._train_ranges`)."""
        if not model_id:
            return None
        flt = self._train_job_params(model_id).get("filter")
        if isinstance(flt, dict) and flt.get("ranges"):
            return flt["ranges"]
        return self.flow._train_ranges(model_id)

    def _train_gap(self, model_id: str | None) -> dict[str, float] | None:
        """Khoảng đệm train–validation của checkpoint (spec 009): ghi trong bộ lọc lúc gửi train; checkpoint train trước
        tính năng này → không có đệm (None, tương đương 0)."""
        if not model_id:
            return None
        flt = self._train_job_params(model_id).get("filter")
        gap = flt.get("gap") if isinstance(flt, dict) else None
        return {g: float(v) for g, v in gap.items()} if isinstance(gap, dict) and gap else None

    def _train_dataset(self, model_id: str | None) -> str | None:
        if not model_id:
            return None
        ds = self._train_job_params(model_id).get("dataset")
        if not ds:
            try:
                ds = getattr(self.flow._shelf_model(model_id), "dataset_id", None)
            except Exception:  # checkpoint không có trong kho (vd số minh hoạ)
                ds = None
        return ds

    def training_seeds(self, dataset_id: str | None) -> set[int] | None:
        """Seed CHÍNH XÁC của dữ liệu train (FR-003a): `meta/selection.json` (`files`: episode_<seed>.npz) hoặc
        `meta/episode_scope.jsonl` (cột `seed` / `file`). Không đọc được → None: không loại kịch bản nào, giữ nguyên dải
        seed dev (1 000 000+, `seed_base`) như trước."""
        if not dataset_id:
            return None
        meta = self._root() / "datasets" / "lerobot" / dataset_id / "meta"

        def seed_of(name: Any) -> int | None:
            stem = Path(str(name)).stem
            tail = stem.rsplit("_", 1)[-1]
            return int(tail) if stem.startswith("episode_") and tail.isdigit() else None

        seeds: set[int] = set()
        try:
            sel = json.loads((meta / "selection.json").read_text(encoding="utf-8"))
            seeds |= {s for s in (seed_of(f) for f in sel.get("files") or []) if s is not None}
        except (OSError, ValueError, AttributeError):
            pass
        for row in read_jsonl(meta / "episode_scope.jsonl"):
            s = row.get("seed")
            s = int(s) if isinstance(s, int) or (isinstance(s, str) and s.isdigit()) else seed_of(row.get("file"))
            if s is not None:
                seeds.add(s)
        return seeds or None

    def _train_seeds(self, model_id: str | None) -> set[int] | None:
        return self.training_seeds(self._train_dataset(model_id))

    def parent_of(self, model_id: str) -> str | None:
        """Checkpoint cha: kế hoạch train lại đã tạo ra `model_id`; job train của run (train tiếp: `init` là đường dẫn
        outputs/<run>/checkpoints/<step>/...); hoặc ghi trong lượt chạy của nó (số minh hoạ)."""
        for plan in self._plans():
            if plan.get("model_id") == model_id and plan.get("parent_model_id"):
                return plan["parent_model_id"]
        with self.paths.session() as con:
            row = one(con, "SELECT params FROM job WHERE type='train' AND json_extract(params, '$.run')=? "
                           "ORDER BY id DESC LIMIT 1", (model_id.split("/")[0],))
        parts = str(json.loads((row or {}).get("params") or "{}").get("init") or "").replace("\\", "/").split("/")
        if len(parts) >= 4 and parts[0] == "outputs" and parts[2] == "checkpoints":
            return f"{parts[1]}/{parts[3]}"
        for version_dir in (self._root() / "results" / sl.TASK).glob("*/dev"):
            for f in (version_dir / self._label(model_id) / "runs").glob("*.json"):
                if not f.name.endswith(".used.json"):
                    parent = json.loads(f.read_text(encoding="utf-8")).get("parent_model_id")
                    if parent:
                        return parent
        return None

    def regression(self, version: str, split: str, base_model_id: str | None, model_id: str,
                   threshold: float) -> ShelfLocalRegression:
        base_model_id = base_model_id or self.parent_of(model_id)
        if not base_model_id:
            raise StudioInvalidError(f"'{model_id}' không có checkpoint cha; chọn checkpoint cũ để so")
        if base_model_id == model_id:
            raise StudioInvalidError("chọn hai checkpoint khác nhau để so sánh")
        base, cand = (self._pool(version, split, m, threshold) for m in (base_model_id, model_id))
        if not any(s["n"] for s in base["suites"]) or not any(s["n"] for s in cand["suites"]):
            raise LookupError("cả hai checkpoint cần có lượt screening trên cùng kịch bản")
        rows = sl.regression(base, cand)
        warnings = []
        if base["key"].get("sim_version") != cand["key"].get("sim_version"):
            warnings.append("hai checkpoint chạy trên phiên bản sim khác nhau; so sánh chỉ để tham khảo")
        missing = [r["suite"] for r in rows if r["change"] == "missing"]
        if missing:
            warnings.append("chỉ một bên đã chạy: " + ", ".join(missing))
        shared = (self._scenarios(version, split, self._label(base_model_id))
                  & self._scenarios(version, split, self._label(model_id)))
        return ShelfLocalRegression(
            version=version, split=split, base_model_id=base_model_id, model_id=model_id, threshold=threshold,
            rows=[RegressionRow(**r) for r in rows], shared_scenarios=len(shared),
            illustrative=base["illustrative"] or cand["illustrative"], warnings=warnings)


class ShelfLocalJobs(_Regression):
    def __init__(self, flow, *, min_dr_delta: float = sl.DEFAULT_MIN_DR_DELTA):
        """`flow`: `FlowJobService` đã nối ở `src/main.py` (paths, hàng đợi job, repository, cổng 1, Isaac, thư mục script)."""
        self.flow = flow
        self.paths, self.jobs = flow.paths, flow.jobs
        if not 0 < min_dr_delta <= 100:
            raise ValueError("min_dr_delta must be in (0, 100]")
        self.min_dr_delta = min_dr_delta

    # ------------------------------------------------------------------ đường dẫn
    def _root(self) -> Path:
        return self.paths.require_root()

    def bench_dir(self, version: str, split: str) -> Path:
        return self._root() / "benchmarks" / sl.TASK / version / split

    def runs_dir(self, version: str, split: str, label: str) -> Path:
        return self._root() / "results" / sl.TASK / version / split / label / "runs"

    def _label(self, model_id: str | None) -> str:
        return self.flow._shelf_label(model_id)

    def _suites(self, asked: list[str] | dict[str, int], faults: bool = False, poses: bool = False) -> list[str]:
        """Suite hợp lệ: các suite sim dựng được, cộng F01–F04 (fault injection) khi chạy với checkpoint, B01–B02, và
        P01–P02 (tư thế vật) khi chạy lượt đánh giá. Không chọn gì = mọi suite trừ B01–B02 (đó là E01 của chính baseline:
        chạy trong lượt của checkpoint thì kết quả của baseline bị ghi thành của checkpoint, script bỏ qua chúng) và trừ
        P01–P02 (bài test edge case: chỉ chạy khi tick thêm)."""
        allowed = (list(SUPPORTED) + (list(sl.FAULT_SUITES) if faults else []) + list(sl.BASELINE_SUITES)
                   + (list(sl.POSE_SUITES) if poses else []))
        names = list(asked) or [s for s in allowed if s not in sl.BASELINE_SUITES and s not in sl.POSE_SUITES]
        bad = [s for s in names if s not in allowed]
        if bad:
            hint = " (F01–F04 cần checkpoint: expert không đi qua policy server)" if any(
                s in sl.FAULT_SUITES for s in bad) else ""
            raise StudioInvalidError(f"sim chưa dựng được suite: {', '.join(bad)} (có: {', '.join(allowed)}){hint}")
        return names

    @staticmethod
    def _is_checkpoint(model_id: str | None) -> bool:
        """F01–F04 đi qua policy server: chỉ checkpoint có; expert và baseline BT thì không."""
        return bool(model_id) and model_id not in BASELINE_MODELS

    def _scenes(self, bench: Path, suite: str) -> list[dict[str, Any]]:
        """Kịch bản của một suite; F0x, B01–B02 và P0x dùng kịch bản E01 với mã có tiền tố."""
        if suite in sl.FAULT_SUITES or suite in sl.BASELINE_SUITES or suite in sl.POSE_SUITES:
            return sl.fault_scenes(read_jsonl(bench / "scenes" / f"{sl.FAULT_BASE}.jsonl"), suite)
        return read_jsonl(bench / "scenes" / f"{suite}.jsonl")

    def _sim_version(self, bench: Path) -> str | None:
        try:
            m = json.loads((bench / "manifest.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        return f"{m.get('map')}+{m.get('fc_version')}+{sl.SIM_REVISION}+{sl.TRIAL_RULE_VERSION}" if m.get("map") else None

    # ------------------------------------------------------------------ kịch bản
    def list_benchmarks(self) -> list[ShelfLocalBenchmark]:
        base = self._root() / "benchmarks" / sl.TASK
        out = []
        for vdir in sorted(p for p in base.glob("v*") if p.is_dir()) if base.is_dir() else []:
            for sdir in sorted(p for p in vdir.iterdir() if p.is_dir()):
                try:
                    m = json.loads((sdir / "manifest.json").read_text(encoding="utf-8"))
                except (OSError, ValueError):
                    m = {}
                feas, used = {}, {}
                for f in sorted((sdir / "scenes").glob("*.jsonl")):
                    rows = read_jsonl(f)
                    feas[f.stem] = sum(1 for r in rows if r.get("feasible"))
                    used[f.stem] = len(rows)
                out.append(ShelfLocalBenchmark(version=vdir.name, split=sdir.name, shelves=int(m.get("shelves", 1)),
                                               sim_version=self._sim_version(sdir), suites=list(m.get("suites", [])),
                                               unsupported=list(m.get("unsupported", [])), feasible_by_suite=feas,
                                               slots_used_by_suite=used, illustrative=bool(m.get("illustrative"))))
        return out

    def submit_benchmark(self, req: ShelfLocalBenchmarkRequest) -> FlowJobSubmitted:
        isaac, sim = self.flow._isaac(), self.flow._script(SIM_SCRIPT)
        suites = self._suites(req.suites)
        bench = self.bench_dir(req.version, req.split)
        if (bench / "manifest.json").is_file():
            raise StudioConflictError(f"kịch bản {req.version}/{req.split} đã có; phiên bản không ghi đè")
        name = f"shelflocal_bench_{req.version}_{req.split}"
        self.flow._no_running(JOB_TYPE, "name", name)
        cmd = ["cmd", "/c", str(isaac), str(sim), "--headless", "--mode", "scenarios", "--bench-dir", str(bench),
               "--version", req.version, "--split", req.split, "--suites", ",".join(suites),
               "--until-feasible", str(req.per_suite)]
        params = {"name": name, "task_id": sl.TASK, "kind": "benchmark", "version": req.version, "split": req.split,
                  "suites": suites, "per_suite": req.per_suite,
                  "result": bench.relative_to(self._root()).as_posix()}
        jid = self.jobs.submit(JOB_TYPE, name, cmd, params, gpu=True)
        return FlowJobSubmitted(id=jid, name=name, result=params["result"])

    def _slots_left(self, bench: Path) -> dict[str, int]:
        return {s: sl.SLOT_CAP - len(self._scenes(bench, s)) for s in sl.SUITE_ORDER}

    # ------------------------------------------------------------------ lượt chạy
    def _runs(self, version: str, split: str, label: str) -> list[dict[str, Any]]:
        d = self.runs_dir(version, split, label)
        out = []
        for f in sorted(d.glob("*.json")) if d.is_dir() else []:
            if f.name.endswith(".used.json"):
                continue
            try:
                run = json.loads(f.read_text(encoding="utf-8"))
            except ValueError:
                continue
            out.append(self._with_status(run))
        return out

    def _with_status(self, run: dict[str, Any]) -> dict[str, Any]:
        if run.get("job_id") is None:
            return run
        with self.paths.session() as con:
            row = one(con, "SELECT status, started, ended FROM job WHERE id=?", (run["job_id"],))
        if row:
            st = row["status"]
            run = {**run, "status": "done" if st == "succeeded" else "failed" if st in ("failed", "cancelled")
                   else "running", "finished": row.get("ended"),
                   "job_status": st}  # trạng thái thật của job: `pool` phân biệt lượt đang chạy với lượt dừng giữa chừng
        return run

    def _trials(self, version: str, split: str, label: str, run_id: str) -> list[dict[str, Any]]:
        """Bản ghi trial của một lượt: bản chấm lại `<run_id>.fc-v2.jsonl` khi có (spec 009), không thì file gốc."""
        d = self.runs_dir(version, split, label)
        rescored = d / f"{run_id}.fc-v2.jsonl"
        return read_jsonl(rescored if rescored.is_file() else d / f"{run_id}.jsonl")

    def dev_trial_records(self, version: str, model_id: str) -> list[tuple[str, dict[str, Any]]]:
        """Read saved Dev trials with run provenance; do not merge repeated scenarios."""
        label = self._label(model_id)
        records = []
        for run in self._runs(version, "dev", label):
            run_id = run.get("run_id")
            if not run_id or run.get("model_id") != model_id:
                continue
            records.extend(
                (run_id, trial) for trial in self._trials(version, "dev", label, run_id)
                if trial.get("scenario") and trial.get("split", "dev") == "dev"
            )
        return records

    def _submit_run(self, kind: str, version: str, split: str, model_id: str | None, threshold: float,
                    suites: dict[str, int], extra: dict[str, Any] | None = None, rounds: bool = False,
                    end_at_handover: bool = False, out_suites: dict[str, int] | None = None,
                    early_stop_e01: bool = False) -> FlowJobSubmitted:
        ranges: dict[str, Any] | None = None
        if split != "dev" and kind != "final":
            raise StudioInvalidError("screening / chạy thêm chỉ chạy trên split dev; split test chỉ qua Final Test")
        test_only = [s for s in suites if s in sl.POSE_TEST_ONLY]
        if split == "dev" and test_only:
            raise StudioInvalidError(f"{', '.join(test_only)} (lộn xộn) chỉ có ở Final Test, không chạy trên dev")
        py, isaac, script = self.flow._train_python(), self.flow._isaac(), self.flow._script(EVAL_SCRIPT)
        self.flow._script(SIM_SCRIPT)
        bench = self.bench_dir(version, split)
        if not (bench / "manifest.json").is_file():
            raise LookupError(f"chưa có kịch bản {version}/{split}")
        is_baseline = model_id in BASELINE_MODELS
        checkpoint = None if (not model_id or is_baseline) else self._root() / self.flow._shelf_model(model_id).path  # FR3 + Static Check; tuyệt đối
        label = self._label(model_id)
        runs_dir = self.runs_dir(version, split, label)
        runs_dir.mkdir(parents=True, exist_ok=True)
        run_id = f"{time.strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:12]}-{kind}"
        sim_version = self._sim_version(bench)
        # A legacy nominal trial must not consume the same layout under the current ID rule.
        # Threshold does not change the physical trial, so it is not part of this deduplication.
        current_runs = [r for r in self._runs(version, split, label) if r.get("sim_version") == sim_version]
        used_trials = [t for r in current_runs for t in self._trials(version, split, label, r["run_id"])
                       if t.get("scenario")]
        # Reserve accepted plans too: queued/running extensions must not draw the same DR twice.
        for running in (r for r in current_runs if r.get("status") == "running"):
            reserved = runs_dir / f"{running['run_id']}.trials.used.json"
            if reserved.is_file():
                used_trials.extend(json.loads(reserved.read_text(encoding="utf-8")))
        used = {t.get("scenario") or t["id"] for t in used_trials}
        if kind == "extend":
            for suite, count in suites.items():
                allocated = {t.get("scenario") or t["id"] for t in used_trials if t.get("suite") == suite
                             and t.get("part", "id") == "id" and t.get("stage") != "refused"
                             and t.get("tote") != "not run"}
                if len(allocated) + count > sl.CAP_TRIALS:
                    raise StudioConflictError(f"{suite}: số trial đã chạy/đặt chỗ + {count} vượt trần {sl.CAP_TRIALS}")
        # kho validation cố định (FR-039): dev lọc theo khoảng huấn luyện của checkpoint, thiếu thì lấy hết, không sinh thêm.
        # spec 009: biết khoảng train → nhiễu lúc đánh giá trên bố cục đã lưu (trong khoảng + `out_suites` ngoài khoảng:
        # dev OOD, test vùng giữ lại); không biết (expert, checkpoint cũ) → chạy kịch bản như đã lưu, như trước
        # baseline (classic_bt / hybrid_bt) như expert: không có khoảng train, chạy kịch bản như đã lưu
        if ranges is None and model_id and not is_baseline:
            ranges = self._train_ranges(model_id)
        gap = self._train_gap(model_id) if ranges else None
        seeds = self._train_seeds(model_id) if model_id and not is_baseline and split == "dev" else None
        trial_file = runs_dir / f"{run_id}.trials.used.json"  # ".used.json": không bị đọc như một lượt chạy
        replay = (*sl.FAULT_SUITES, *sl.BASELINE_SUITES, *sl.POSE_SUITES)  # F0x / B0x / P0x chạy lại kịch bản E01
        # Biết khoảng train: F0x / P0x như E01 (bố cục đã lưu + nhiễu rút trong khoảng train, trên test: vùng tham chiếu
        # của Final), cộng phần riêng (lỗi qua proxy / tư thế vật). Lọc kịch bản E01 đã lưu theo khoảng thì checkpoint
        # train lệch khỏi giá trị đã lưu (vd. visual 15–40, kịch bản ~50) không còn lượt nào: bài test bị bỏ âm thầm.
        noisy_replay = (*sl.FAULT_SUITES, *sl.POSE_SUITES) if ranges else ()
        normal = {s: m for s, m in suites.items() if s not in replay or s in noisy_replay}
        faults = {s: m for s, m in suites.items() if s in replay and s not in noisy_replay}
        if ranges and (normal or out_suites):
            layouts = [x for f in sorted((bench / "scenes").glob("*.jsonl")) for x in read_jsonl(f) if x.get("feasible")]
            noisy = sl.plan_noisy(layouts, used, ranges, gap, normal, out_suites, split, seeds,
                                  resample=kind in DR_RESAMPLE, used_trials=used_trials, min_dr_delta=self.min_dr_delta)
            fault_ranges = sl.final_id_ranges(ranges, gap) if split == "test" else ranges
            fplan = sl.plan_trials({s: self._scenes(bench, s) for s in faults}, used, fault_ranges, faults,
                                   None if split == "test" else gap, seeds) \
                if faults else {"take": {}, "short": {}, "skip": sorted(used), "seed_overlap": 0}
            plan = {"take": {**noisy["take"], **fplan["take"]}, "short": {**noisy["short"], **fplan["short"]},
                    "skip": fplan["skip"], "seed_overlap": noisy["seed_overlap"],
                    "take_out": noisy["take_out"], "short_out": noisy["short_out"]}
            trial_file.write_text(json.dumps(noisy["trials"]), encoding="utf-8")
        else:
            plan = {**sl.plan_trials({s: self._scenes(bench, s) for s in suites}, used, ranges, suites, gap, seeds),
                    "take_out": {}, "short_out": {}}
            trial_file = None
        if not plan["take"] and not plan["take_out"]:
            if kind in DR_RESAMPLE and ranges:
                raise StudioConflictError("không còn cấu hình DR đủ khác biệt trên các bố cục hợp lệ; "
                                          "không tạo thêm lượt gần trùng")
            raise StudioConflictError("không còn kịch bản " + ("trong khoảng huấn luyện " if ranges else "")
                                      + "chưa dùng cho các suite đã chọn: " + ", ".join(suites))
        requested, suites = dict(suites), plan["take"]
        sim_suites = {s: suites.get(s, 0) + plan["take_out"].get(s, 0)
                      for s in dict.fromkeys([*suites, *plan["take_out"]])}
        used_file = runs_dir / f"{run_id}.used.json"
        used_file.write_text(json.dumps(plan["skip"]), encoding="utf-8")
        cmd = [str(py), "-u", str(script), "--isaac", str(isaac), "--bench-dir", str(bench), "--split", split,
               "--version", version, "--suites", ",".join(f"{s}:{m}" for s, m in sim_suites.items()),
               "--skip-used", str(used_file), "--results", str(runs_dir / f"{run_id}.jsonl"), "--run-id", run_id]
        if trial_file is not None:
            cmd += ["--trial-plan", str(trial_file)]
        if is_baseline:
            cmd += ["--baseline", model_id]
        elif checkpoint:
            cmd += ["--checkpoint", str(checkpoint)]
        if rounds:  # spec 009 FR-E04: vòng 10 lần, dừng suite khi cận trên Wilson < ngưỡng (không xét va kệ)
            cmd += ["--round", str(ROUND_SIZE), "--stop-below", f"{threshold:g}"]
        if end_at_handover:
            cmd += ["--end-at-handover"]
        if early_stop_e01 and split == "dev":
            cmd += ["--early-stop-e01", "--early-stop-threshold", f"{threshold:g}"]
        if os.environ.get("STUDIO_SIM_RENDER") == "on-demand":  # chỉ bật sau khi render_parity_check.py đạt
            cmd += ["--render", "on-demand"]
        expert_range = self._expert_range()
        if expert_range:  # spec 009: handover.in_range; không có file thì để "chưa đo"
            cmd += ["--expert-range", str(expert_range)]
        if os.environ.get("STUDIO_SHELF_VIDEO", "1") != "0":
            # video lấy mẫu: hạn mức tính trên các lượt cùng khóa gộp (cùng nhãn, phiên bản, split, phiên bản sim)
            counts: dict[str, int] = {}
            for r in current_runs:
                for row in read_jsonl(runs_dir / "media" / r["run_id"] / "index.jsonl"):
                    if row.get("video"):
                        key = f"{row.get('suite')}|{row.get('class')}"
                        counts[key] = counts.get(key, 0) + 1
            quota_file = runs_dir / f"{run_id}.media.used.json"  # ".used.json": không bị đọc như một lượt chạy
            quota_file.write_text(json.dumps({"counts": counts}), encoding="utf-8")
            cmd += ["--media-dir", str(runs_dir / "media" / run_id), "--media-quota", str(quota_file),
                    "--media-label", label]
        name = f"shelflocal_{kind}_{label}_{run_id}"
        params = {"name": name, "task_id": sl.TASK, "kind": kind, "run_id": run_id, "version": version, "split": split,
                  "model_id": model_id, "label": label, "suites": suites, "out_suites": plan["take_out"],
                  "result": (runs_dir / f"{run_id}.jsonl").relative_to(self._root()).as_posix()}
        jid = self.jobs.submit(JOB_TYPE, name, cmd, params, gpu=True)
        run = {"run_id": run_id, "kind": kind, "task": sl.TASK, "label": label, "model_id": model_id, "version": version,
               "split": split, "sim_version": sim_version, "threshold": threshold, "suites": suites,
               "job_id": jid, "status": "running", "started": time.strftime("%Y-%m-%dT%H:%M:%S"), "finished": None,
               "requested": requested, "short": plan["short"], "train_ranges": ranges, "train_gap": gap,
               "out_suites": plan["take_out"], "requested_out": dict(out_suites or {}), "short_out": plan["short_out"],
               "seed_overlap": plan.get("seed_overlap", 0), "rounds": rounds, "end_at_handover": end_at_handover,
               "dr_min_delta": self.min_dr_delta, "dr_resampling": kind in DR_RESAMPLE and bool(ranges)}
        run.update(extra or {})
        (runs_dir / f"{run_id}.json").write_text(json.dumps(run, indent=1), encoding="utf-8")
        return FlowJobSubmitted(id=jid, name=name, result=params["result"])

    def submit_screening(self, req: ShelfLocalScreeningRequest) -> FlowJobSubmitted:
        suites = {s: req.trials_per_suite
                  for s in self._suites(req.suites, faults=self._is_checkpoint(req.model_id), poses=True)}
        out = {s: req.ood_trials_per_suite for s in suites if sl.SUITE_VARY.get(s)} \
            if req.ood_trials_per_suite and req.model_id else None  # OOD chỉ có nghĩa với khoảng train của checkpoint
        return self._submit_run("screening", req.version, req.split, req.model_id, req.threshold, suites,
                                rounds=req.rounds, end_at_handover=req.end_at_handover, out_suites=out,
                                early_stop_e01=req.early_stop_e01)

    def submit_extend(self, req: ShelfLocalExtendRequest) -> FlowJobSubmitted:
        if not req.suites:
            raise StudioInvalidError("chọn ít nhất một suite để chạy thêm")
        self._suites(list(req.suites), faults=self._is_checkpoint(req.model_id), poses=True)
        if any(m < 1 for m in req.suites.values()):
            raise StudioInvalidError("số trial thêm phải ≥ 1")
        if req.split != "dev":
            raise StudioInvalidError("screening / chạy thêm chỉ chạy trên split dev; split test chỉ qua Final Test")
        label = self._label(req.model_id)
        bench = self.bench_dir(req.version, req.split)
        key = {"task": sl.TASK, "label": label, "version": req.version, "split": req.split,
               "sim_version": self._sim_version(bench), "threshold": req.threshold}
        runs = self._runs(req.version, req.split, label)
        screens = [r for r in runs if r.get("kind") == "screening"]
        if not screens:
            raise StudioConflictError("chưa có lượt screening cùng checkpoint / kịch bản để gộp")
        current_screens = [r for r in screens if r.get("sim_version") == key["sim_version"]]
        if not current_screens:
            raise StudioConflictError("chưa có lượt screening theo luật đánh giá hiện tại; "
                                      "hãy chạy screening mới trước khi chạy thêm")
        if not any(not sl.compare_keys(sl.merge_key(r), key) for r in current_screens):
            raise StudioConflictError(json.dumps({"detail": "khác khóa gộp với lượt screening",
                                                  "mismatch": sl.compare_keys(sl.merge_key(current_screens[-1]), key)},
                                                 ensure_ascii=False))
        res = self._pool(req.version, req.split, req.model_id, req.threshold)
        by = {s["suite"]: s for s in res["suites"]}
        for s, m in req.suites.items():
            if by[s]["n"] + m > sl.CAP_TRIALS:
                raise StudioConflictError(f"{s}: {by[s]['n']} + {m} trial vượt trần {sl.CAP_TRIALS}")
            can_resample = self._is_checkpoint(req.model_id) and bool(self._train_ranges(req.model_id))
            if m > by[s]["slots_left"] and not can_resample:
                raise StudioConflictError(f"{s}: hết kịch bản chưa dùng (còn {by[s]['slots_left']} slot)")
        return self._submit_run("extend", req.version, req.split, req.model_id, req.threshold, dict(req.suites),
                                rounds=req.rounds, end_at_handover=req.end_at_handover)

    def list_runs(self, version: str | None, split: str | None, model_id: str | None) -> list[ShelfLocalRun]:
        base = self._root() / "results" / sl.TASK
        out = []
        for f in sorted(base.glob("*/*/*/runs/*.json")) if base.is_dir() else []:
            if f.name.endswith(".used.json"):
                continue
            try:
                run = self._with_status(json.loads(f.read_text(encoding="utf-8")))
            except ValueError:
                continue
            if (version and run.get("version") != version) or (split and run.get("split") != split) or \
                    (model_id is not None and run.get("model_id") != model_id):
                continue
            rescored = f.with_name(f.stem + ".fc-v2.jsonl")
            trials = read_jsonl(rescored if rescored.is_file() else f.with_suffix(".jsonl"))
            fields = {k: run.get(k) for k in ShelfLocalRun.model_fields if k not in ("summary", "scoring_version")}
            for k in ("short", "out_suites", "short_out"):
                fields[k] = fields.get(k) or {}  # lượt cũ / số minh hoạ ghi null
            out.append(ShelfLocalRun(**fields, summary=sl.summarize_run(trials) if trials else None,
                                     scoring_version=sl.run_scoring_version(trials)))
        return sorted(out, key=lambda r: r.started or "", reverse=True)

    # ------------------------------------------------------------------ kết quả gộp
    def _pool(self, version: str, split: str, model_id: str | None, threshold: float, *,
              final_attempt: dict[str, Any] | None = None) -> dict[str, Any]:
        label = self._label(model_id)
        bench = self.bench_dir(version, split)
        runs = self._runs(version, split, label)
        trials = {r["run_id"]: self._trials(version, split, label, r["run_id"]) for r in runs}
        key = {"task": sl.TASK, "label": label, "version": version, "split": split,
               "sim_version": self._sim_version(bench), "threshold": threshold}
        ranges = self._train_ranges(model_id) if model_id else None
        if ranges is None:  # model không có trong kho (vd: số minh hoạ): phạm vi ghi trong lượt chạy, nếu có
            ranges = next((r["train_ranges"] for r in reversed(runs) if r.get("train_ranges")), None)
        gap = (self._train_gap(model_id) if model_id else None) or next(
            (r["train_gap"] for r in reversed(runs) if r.get("train_gap")), None)
        legacy_final = False
        if final_attempt is not None:
            freeze = final_attempt["freeze"]
            runs = final_attempt["runs"]
            trials = {r["run_id"]: trials[r["run_id"]] for r in runs}
            key["sim_version"] = final_attempt["sim_version"]
            # New freezes snapshot these values. Older runs already stored them.
            source = runs[-1] if runs else {}
            ranges = freeze.get("train_ranges", source.get("train_ranges", ranges))
            gap = freeze.get("train_gap", source.get("train_gap", gap))
            legacy_final = final_attempt["trial_rule"] == "legacy"
        seeds = self._train_seeds(model_id) if model_id and split == "dev" else None
        out = sl.pool(runs, trials, key, ranges, self._slots_left(bench),
                      gpu_cost_per_hour=getattr(self.flow, "gpu_cost_per_hour", None), gap=gap, exclude_seeds=seeds, legacy_final=legacy_final)
        out["illustrative"] = any(r.get("illustrative") for r in runs)
        included = {r["run_id"] for r in runs} - {e["run_id"] for e in out["excluded_runs"]}
        out["stopped_suites"] = sl.stopped_suites([t for rid in included for t in trials.get(rid, [])])
        return out

    def pooled(self, version: str, split: str, model_id: str | None, threshold: float) -> dict[str, Any]:
        """Kết quả gộp không kèm thời gian từng khâu (không đọc dataset train): bằng chứng duyệt, danh sách Pipeline."""
        return self._pool(version, split, model_id, threshold)

    def results(self, version: str, split: str, model_id: str | None, threshold: float) -> ShelfLocalResult:
        res = self._pool(version, split, model_id, threshold)
        res["suites"] = [PooledSuiteResult(**s) for s in res["suites"]]
        res["out_suites"] = [PooledSuiteResult(**s) for s in res["out_suites"]]
        res["phase_timing"] = self._phase_timing(version, split, model_id, threshold)
        return ShelfLocalResult(**res, estimate_s_per_trial=SECONDS_PER_TRIAL)

    def _phase_timing(self, version: str, split: str, model_id: str | None, threshold: float) -> list[dict[str, Any]]:
        """Thời gian từng khâu của policy so với dải expert (spec 009 US3); dải expert lấy từ dataset train của checkpoint.
        Lỗi đọc dataset → các khâu vẫn có số của policy, dải expert để trống."""
        from src.services import shelf_local_phases as ph

        label = self._label(model_id)
        rows: dict[str, dict[str, Any]] = {}
        for r in sorted(self._runs(version, split, label), key=lambda r: r.get("started") or ""):
            for t in self._trials(version, split, label, r["run_id"]):
                if t.get("scenario") and t.get("stage") != "refused":
                    rows[t["scenario"]] = t
        if not rows:
            return []
        expert = None
        ds = self._train_dataset(model_id)
        if ds:
            try:
                d = self._root() / "datasets" / "lerobot" / ds
                expert = ph.profile(ph.segment(d, self._root() / "cache" / "phases"))
            except (OSError, ValueError, KeyError) as e:
                log.info("không phân khâu được %s: %s", ds, e)
        return ph.phase_timing(list(rows.values()), expert)

    # ------------------------------------------------------------------ chấm lại (spec 009 US0)
    def _expert_range(self) -> Path | None:
        """File dải bàn giao của expert mới nhất (`er-vN.json`, N lớn nhất); None khi chưa dựng (in_range = chưa đo)."""
        d = self._root() / "benchmarks" / sl.TASK / "expert_range"
        files = [f for f in d.glob("er-v*.json") if f.stem[4:].isdigit()] if d.is_dir() else []
        return max(files, key=lambda f: int(f.stem[4:])) if files else None

    def submit_rescore(self, req: ShelfLocalRescoreRequest) -> FlowJobSubmitted:
        """Job CPU chấm lại các lượt đã lưu theo fc-v2: ghi `*.fc-v2.jsonl` bên cạnh, file gốc giữ nguyên. Mặc định cả
        split; từ chối bộ số minh hoạ (manifest `illustrative`)."""
        bench = self.bench_dir(req.version, req.split)
        try:
            manifest = json.loads((bench / "manifest.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            manifest = None
        if manifest is None:
            raise LookupError(f"chưa có kịch bản {req.version}/{req.split}")
        if manifest.get("illustrative"):
            raise StudioInvalidError(f"bộ {req.version} là số minh hoạ: không chấm lại")
        base = self._root() / "results" / sl.TASK / req.version / req.split
        labels = req.labels or (sorted(p.name for p in base.iterdir() if (p / "runs").is_dir()) if base.is_dir() else [])
        dirs = [base / lab / "runs" for lab in labels if (base / lab / "runs").is_dir()]
        if not dirs:
            raise LookupError(f"không có lượt nào để chấm lại trong {req.version}/{req.split}")
        script = self.flow._script(RESCORE_SCRIPT)
        py = getattr(self.flow, "backend_python", None) or sys.executable
        cmd = [str(py), "-u", str(script), "--to", "fc-v2"]
        for d in dirs:
            cmd += ["--runs-dir", str(d)]
        latest = self._expert_range()
        if latest:
            cmd += ["--expert-range", str(latest)]
        name = f"shelflocal_rescore_{req.version}_{req.split}"
        self.flow._no_running("rescore", "name", name)
        params = {"name": name, "task_id": sl.TASK, "kind": "rescore", "version": req.version, "split": req.split,
                  "labels": labels, "result": base.relative_to(self._root()).as_posix()}
        jid = self.jobs.submit("rescore", name, cmd, params, gpu=False)
        return FlowJobSubmitted(id=jid, name=name, result=params["result"])

    # ------------------------------------------------------------------ sinh dataset
    def _gen_used_blocks(self, root: Path) -> set[int]:
        used: set[int] = set()
        with self.paths.session() as con:
            rows = con.execute("SELECT params FROM job WHERE type='generate'").fetchall()
        for row in rows:
            p = json.loads(row[0] or "{}") or {}
            if p.get("task_id") == sl.TASK and isinstance(p.get("seed_base"), int):
                used.add(p["seed_base"] // GEN_BLOCK)
        for f in (root / "datasets" / "raw").glob("shelf_local_*/episode_*.npz"):
            try:
                used.add(int(f.stem.split("_")[-1]) // GEN_BLOCK)
            except ValueError:
                continue
        return used

    def submit_generate(self, req: ShelfLocalGenerateRequest) -> FlowJobSubmitted:
        py, isaac, pipeline = self.flow._train_python(), self.flow._isaac(), self.flow._script(PIPELINE_SCRIPT)
        self.flow._script(SIM_SCRIPT)
        ranges = {g: (float(v[0]), float(v[1])) for g, v in req.ranges.items()}
        errors = check_ranges(ranges)
        if errors:
            raise StudioInvalidError("phạm vi không hợp lệ: " + "; ".join(errors))
        root = self._root()
        ds = f"shelf_local_{req.name}"
        if (root / "datasets" / "lerobot" / ds).exists() or (root / "datasets" / "raw" / ds).exists():
            raise StudioConflictError(f"dataset {ds} đã có; chọn tên bộ khác (app không ghi đè dữ liệu cũ)")
        self.flow._no_running("generate", "set", req.name)
        used = self._gen_used_blocks(root)
        free = [b for b in GEN_SLOTS[req.seed_range] if b // GEN_BLOCK not in used]
        if not free:
            raise StudioConflictError(f"dải seed {req.seed_range} của tác vụ đã dùng hết khối")
        seed_base = free[0]
        rjson = {g: [lo, hi] for g, (lo, hi) in ranges.items()}
        cmd = [str(py), "-u", str(pipeline), "--isaac", str(isaac), "--raw", str(root / "datasets" / "raw" / ds),
               "--out", str(root / "datasets" / "lerobot" / ds), "--repo-id", f"local/{ds}", "--demos", str(req.demos),
               "--seed-base", str(seed_base), "--ranges", json.dumps(rjson, separators=(",", ":")),
               "--shelves", str(req.shelves)]
        result = f"datasets/lerobot/{ds}"
        randomize = any(lo != hi for g, (lo, hi) in ranges.items() if g in APPLIED)
        params = {"set": req.name, "task_id": sl.TASK, "episodes": req.demos, "seed_range": req.seed_range,
                  "seed_base": seed_base, "randomize": randomize, "ranges": rjson, "preset": req.preset,
                  "shelves": req.shelves, "dataset": ds, "result": result,
                  "instance_role": self.flow.device.instance_role}
        jid = self.jobs.submit("generate", req.name, cmd, params, gpu=True)
        return FlowJobSubmitted(id=jid, name=req.name, result=result)

    # ------------------------------------------------------------------ kiểm tra cuối (split test, một lần)
    def _freezes(self, version: str) -> list[dict[str, Any]]:
        return read_jsonl(self._root() / "results" / sl.TASK / version / "test" / "freezes.jsonl")

    def _retired(self, version: str) -> bool:
        return (self._root() / "benchmarks" / sl.TASK / version / "retired.json").is_file()

    @staticmethod
    def _trial_rule(record: dict[str, Any]) -> str:
        if record.get("trial_rule"):
            return record["trial_rule"]
        return next((v for v in (record.get("sim_version") or "").split("+")
                     if v.startswith("id-domain-")), "legacy")

    @classmethod
    def _protocol(cls, record: dict[str, Any]) -> tuple[str, str]:
        """Evaluation protocol of a run / freeze: trial rule + simulator revision (history only, never a UI label)."""
        parts = (record.get("sim_version") or "").split("+")
        sim = next((v for v in parts if v[:3] == "sim" and v[3:].isdigit()), sl.LEGACY_SIM_REVISION)
        return cls._trial_rule(record), sim

    def _final_attempts(self, version: str, model_id: str) -> list[dict[str, Any]]:
        """Keep each frozen attempt associated with its own job and recorded trials."""
        freezes = [f for f in self._freezes(version) if f.get("model_id") == model_id]
        finals = [r for r in self._runs(version, "test", self._label(model_id)) if r.get("kind") == "final"]
        attempts = []
        assigned: set[str] = set()
        for freeze in freezes:
            job_id = freeze.get("job_id")
            if job_id is not None:
                # Job chạy trên runner ở máy khác: file kết quả đồng bộ về chỉ có `origin_job_id`, `job_id` để trống
                runs = [r for r in finals if job_id in (r.get("job_id"), r.get("origin_job_id"))]
            else:
                # Legacy freezes did not record job_id. Prefer their embedded snapshot;
                # use the only run only when the association is unambiguous.
                runs = [r for r in finals if r["run_id"] not in assigned and
                        r.get("freeze", {}).get("frozen_at") == freeze.get("frozen_at")
                        and freeze.get("frozen_at") is not None
                        and self._trial_rule(r.get("freeze") or r) == self._trial_rule(freeze)]
                if not runs and len(freezes) == 1 and len(finals) == 1:
                    runs = finals
                if len(runs) == 1:
                    job_id = runs[0].get("job_id")
            assigned.update(r["run_id"] for r in runs)
            status = None
            if job_id is not None:
                with self.paths.session() as con:
                    row = one(con, "SELECT status FROM job WHERE id=?", (job_id,))
                status = row["status"] if row else None
                if status is None and runs and all(r.get("status") == "done" and r.get("finished") for r in runs):
                    status = "succeeded"  # job không có trên máy này (chạy ở runner khác) nhưng file ghi đã chạy xong
            trials = sum(1 for r in runs for t in self._trials(
                version, "test", self._label(model_id), r["run_id"]) if t.get("scenario"))
            source = {**(runs[-1] if runs else {}), **freeze}
            ended = job_id is None or status in ("failed", "cancelled", "canceled", "interrupted")
            attempts.append({"freeze": freeze, "job_id": job_id, "job_status": status,
                             "runs": runs, "trials": trials, "void": ended and trials == 0,
                             "trial_rule": self._trial_rule(source), "protocol": self._protocol(source),
                             "sim_version": source.get("sim_version")})
        return attempts

    @staticmethod
    def _final_blocker(attempts: list[dict[str, Any]]) -> dict[str, Any] | None:
        # Do not start the new protocol alongside an unfinished older Final.
        active = next((a for a in reversed(attempts) if a["job_status"] in ("queued", "running")
                       or (a["job_id"] is not None and a["job_status"] is None)), None)
        if active is not None:
            return active
        # One attempt with data per protocol (trial rule + sim revision): a protocol change allows one new Final.
        return next((a for a in reversed(attempts)
                     if a["protocol"] == (sl.TRIAL_RULE_VERSION, sl.SIM_REVISION) and not a["void"]), None)

    # ------------------------------------------------------------------ Jetson Check (cổng 2) của tác vụ
    def _franka_embodiment(self) -> Path:
        """`embodiment.yaml` của Franka: design/ (kéo từ HF) trước, rồi robot-resource/ cạnh code."""
        candidates = []
        try:
            candidates.append(self.paths.design / "franka_fr3" / "embodiment.yaml")
        except StudioUnavailableError:
            pass
        candidates.append(FRANKA_EMBODIMENT)
        for c in candidates:
            if c.is_file():
                return c
        raise StudioInvalidError(f"thiếu embodiment của Franka: {', '.join(str(c) for c in candidates)}")

    def jetson_trials(self, version: str, model_id: str, n: int) -> list[dict[str, Any]]:
        """Kịch bản của Jetson Check: `n` trial đầu tiên mà Noise Check (Dev) của checkpoint đã chạy (trong khoảng, không
        phải suite lỗi cố ý / baseline), đúng bố cục và nhiễu đã dùng (`*.trials.used.json`; lượt cũ không có file đó thì
        kịch bản như đã lưu). Như ORCA: Jetson chạy lại cảnh của lần kiểm trong sim để so được từng cặp."""
        label = self._label(model_id)
        bench = self.bench_dir(version, "dev")
        replay = (*sl.FAULT_SUITES, *sl.BASELINE_SUITES, *sl.POSE_SUITES)
        planned: dict[str, dict[str, Any]] = {}
        ids: list[str] = []
        for run in sorted(self._runs(version, "dev", label), key=lambda r: r.get("started") or ""):
            tf = self.runs_dir(version, "dev", label) / f"{run['run_id']}.trials.used.json"
            if tf.is_file():
                for x in json.loads(tf.read_text(encoding="utf-8")):
                    planned.setdefault(x["id"], x)
            for t in self._trials(version, "dev", label, run["run_id"]):
                sid = t.get("scenario")
                if sid and t.get("suite") not in replay and t.get("part", "id") == "id" and sid not in ids:
                    ids.append(sid)
        scenes = {x["id"]: x for f in sorted((bench / "scenes").glob("*.jsonl")) for x in read_jsonl(f)} \
            if any(i not in planned for i in ids) else {}
        out = [planned.get(i) or scenes.get(i) for i in ids]
        return [x for x in out if x][:n]

    def submit_jetson(self, model_id: str, episodes: int = 20) -> FlowJobSubmitted:
        """Jetson Check của tác vụ lấy hàng và bàn giao (như cổng 2 của ORCA, `FlowJobService.submit_gate2`): export bundle
        (embodiment Franka, namespace `franka_sim`) → deploy để đánh giá → sim trên máy này với model trên Jetson qua ROS 2,
        trên các trial Noise Check (Dev) đã chạy → báo cáo cổng 2 (success ≥ 80 %, p95 suy luận ≤ 200 ms)."""
        from src.services.flow_jobs import EXEC_STEPS, FLOW_RUNNER, GATE2_REPORT, SAFE
        from src.services.review_evidence import _vnum, pooled_outcome

        d = self.flow.device
        if not d.configured:
            raise StudioInvalidError("bỏ qua: máy này không có thiết bị (chưa cấu hình STUDIO_JETSON_HOST / "
                                     "STUDIO_JETSON_AGENT_URL). Kiểm tra trên thiết bị chạy trên server của lab có Jetson")
        m = self.flow._shelf_model(model_id)  # có trong chỉ mục, robot FR3, qua Static Check
        family = (m.model_type or "act").lower()
        if family not in JETSON_FAMILIES:
            raise StudioInvalidError(f"Jetson Check chỉ hỗ trợ ACT, SmolVLA và TurboVLA, model này là {family}")
        dev_label = self._label(model_id)
        versions = sorted((v for v in self.evaluated_models().get(model_id) or set()
                           if self._runs(v, "dev", dev_label)), key=_vnum)
        if not versions:
            raise StudioConflictError(f"'{model_id}' chưa có Noise Check (Dev): chạy screening trước Jetson Check")
        version = versions[-1]
        res = self.pooled(version, "dev", model_id, 0.8)
        outcome = pooled_outcome(res.get("suites") or [], res.get("stopped_suites"))
        if outcome and outcome[0] == "fail":
            raise StudioConflictError(f"2. Noise Check (Dev) không đạt cho '{model_id}' ({outcome[1]}) nên không thể "
                                      "chạy Jetson Check")
        trials = self.jetson_trials(version, model_id, episodes)
        if not trials:
            raise StudioConflictError(f"không tìm thấy trial Noise Check (Dev) nào của '{model_id}' trên {version}")
        py, isaac, script = self.flow._train_python(), self.flow._isaac(), self.flow._script(EVAL_SCRIPT)
        # TurboVLA có exporter riêng (tự chạy lại dưới STUDIO_TURBOVLA_PYTHON); ACT / SmolVLA dùng export_bundle.py
        export = self.flow._script("export_turbovla_bundle.py" if family == "turbovla" else "export_bundle.py")
        deploy = self.flow._script("deploy_jetson.py")
        self.flow._script(SIM_SCRIPT)
        embodiment = self._franka_embodiment()
        label = SAFE.sub("-", model_id)[:100].strip("-")
        self.flow._no_running("gate2", "label", label)
        root = self._root()
        stamp = time.strftime("%Y%m%d-%H%M%S")
        bundle_version = f"web-{stamp}"
        device_tag = SAFE.sub("-", (d.device_label or "jetson").lower()).strip("-")[:40]
        run = f"{label}__{device_tag}__{time.strftime('%Y%m%d')}"
        profile = SAFE.sub("-", m.run_id or model_id)[:100].strip("-")
        bundle = root / "bundles" / f"{profile}_{bundle_version}.zip"
        work = root / "logs" / "studio" / "gate2" / f"{run}_{time.strftime('%H%M%S')}"
        work.mkdir(parents=True, exist_ok=False)
        plan_file = work / "trials.json"  # kết quả ở thư mục job, không vào lượt screening (không gộp vào Noise Check)
        plan_file.write_text(json.dumps(trials, ensure_ascii=False), encoding="utf-8")
        episodes_file = work / "episodes.jsonl"
        per_suite: dict[str, int] = {}
        for t in trials:
            per_suite[t["suite"]] = per_suite.get(t["suite"], 0) + 1
        ssh = ["--host", d.host] + (["--user", d.user] if d.user else []) + (
            ["--identity-file", d.identity_file] if d.identity_file else [])
        ros = isaac.parent / "exts" / "isaacsim.ros2.core" / d.ros_distro
        sim_cmd = [str(py), "-u", str(script), "--isaac", str(isaac), "--bench-dir", str(self.bench_dir(version, "dev")),
                   "--split", "dev", "--version", version,
                   "--suites", ",".join(f"{s}:{k}" for s, k in per_suite.items()), "--trial-plan", str(plan_file),
                   "--results", str(episodes_file), "--run-id", f"{stamp}-jetson", "--exec-steps", str(EXEC_STEPS),
                   "--agent-url", d.agent_url, "--agent-profile", profile, "--agent-version", bundle_version,
                   "--agent-namespace", JETSON_NAMESPACE]
        expert_range = self._expert_range()
        if expert_range:
            sim_cmd += ["--expert-range", str(expert_range)]
        steps = [
            {"name": f"export {profile}", "cwd": str(self.flow.scripts.parent), "env": {},
             "cmd": [str(py), "-u", str(export), "--checkpoint", str(root / m.path),
                     *(["--family", family] if family != "turbovla" else []),
                     "--robot-id", FRANKA_ROBOT, "--embodiment", str(embodiment),
                     "--sim-namespace", JETSON_NAMESPACE, "--id", profile, "--version", bundle_version,
                     "--out", str(bundle), "--exec-steps", str(EXEC_STEPS), *JETSON_PROVIDER.get(family, [])]},
            # --force: deploy để đánh giá (chưa có báo cáo cổng 2 vì job này tạo ra nó); chỉ namespace sim
            {"name": f"deploy {profile} (để đánh giá)", "cwd": str(self.flow.scripts.parent), "env": {},
             "cmd": [str(py), "-u", str(deploy), "--bundle", str(bundle), *ssh, "--force"]},
            {"name": "sim trên máy này, model trên Jetson", "cwd": str(self.flow.scripts.parent),
             "env": {"ROS_DISTRO": d.ros_distro, "PATH": ["prepend", str(ros / "lib")],
                     "ROS_RCLPY_PATH": str(ros / "rclpy"), "ROS_DOMAIN_ID": "0", "ROS_LOCALHOST_ONLY": "0",
                     "ROS_AUTOMATIC_DISCOVERY_RANGE": "SUBNET", "RMW_IMPLEMENTATION": "rmw_fastrtps_cpp"},
             "cmd": sim_cmd},
        ]
        out_dir = root / "results" / "gate2"
        report_plan = {"episodes": str(episodes_file), "out_dir": str(out_dir), "run": run, "version": bundle_version,
                       "models": [{"model_id": model_id, "profile": profile, "item": None, "bundle": str(bundle)}],
                       "device_label": d.device_label, "sim_host": socket.gethostname(), "operator": "web",
                       "since": time.strftime("%Y-%m-%d %H:%M:%S"), "instance_role": d.instance_role,
                       "ssh": {"host": d.host, "user": d.user, "identity_file": d.identity_file}}
        (work / "report.json").write_text(json.dumps(report_plan, ensure_ascii=False, indent=1), encoding="utf-8")
        steps.append({"name": "ghi kết quả kiểm tra trên thiết bị", "cwd": str(Path(__file__).resolve().parents[2]),
                      "env": {}, "cmd": [sys.executable, str(GATE2_REPORT), "--plan", str(work / "report.json")]})
        plan = {"steps": steps, "status": str(work / "status.json")}
        (work / "plan.json").write_text(json.dumps(plan, ensure_ascii=False, indent=1), encoding="utf-8")
        result = f"results/gate2/{run}.json"
        params = {"label": label, "run": run, "version": bundle_version, "task_id": sl.TASK, "episodes": len(trials),
                  "models": {"model": model_id}, "benchmark": version, "deploy": "để đánh giá (namespace sim)",
                  "device": d.device_label, "result": result,
                  "status": str((work / "status.json").relative_to(root)).replace("\\", "/"),
                  "instance_role": d.instance_role}
        jid = self.jobs.submit("gate2", run, [sys.executable, str(FLOW_RUNNER), "--plan", str(work / "plan.json")],
                               params, gpu=True)
        return FlowJobSubmitted(id=jid, name=run, result=result)

    def submit_final_test(self, req: ShelfLocalFinalTestRequest, user: str | None) -> FlowJobSubmitted:
        """Luật như `/shelf/final-test` (research R12): ba xác nhận; có lượt screening dev cùng checkpoint và cùng ngưỡng;
        lý do ≥ 15 ký tự khi còn suite dev chưa Đạt; kịch bản chưa dùng cho phát triển; một lần mỗi checkpoint / luật dựng trial.

        Bản đóng băng ghi ngay khi job đã vào hàng chờ (kèm `job_id`), trước khi job chạy: lần chạy dở vẫn tính là đã dùng.
        Xếp job lỗi thì không ghi gì, chạy lại được. Lần trước dừng mà chưa ghi trial nào (chưa xem dữ liệu giữ riêng) cũng
        chạy lại được."""
        if getattr(req, "end_at_handover", False):  # spec 009 FR-E05: kiểm tra cuối luôn đo cả phần tote
            raise StudioInvalidError("Kiểm tra cuối không dùng chế độ dừng ở bàn giao")
        if len(req.confirmations) != 3 or not all(req.confirmations):
            raise StudioInvalidError("cần đủ ba xác nhận trước kiểm tra cuối")
        if self._retired(req.version):
            raise StudioConflictError(f"kịch bản {req.version} đã dùng cho phát triển; cần bộ mới")
        attempts = self._final_attempts(req.version, req.model_id)
        prev = attempts[-1] if attempts else None
        blocker = self._final_blocker(attempts)
        if blocker is not None:
            prev = blocker
            what = f"đang chờ / chạy (job #{prev['job_id']})" if prev["job_status"] in ("queued", "running") \
                else "đã chạy"
            raise StudioConflictError(f"'{req.model_id}' đã có kiểm tra cuối trên {req.version} {what}; không chạy lại")
        test = self.bench_dir(req.version, "test")
        if not (test / "manifest.json").is_file():
            raise LookupError(f"chưa có phần kiểm tra cuối (split test) của kịch bản {req.version}")
        label = self._label(req.model_id)
        screens = [r for r in self._runs(req.version, "dev", label) if r.get("kind") == "screening"]
        if not screens:
            raise StudioInvalidError(f"'{req.model_id}' chưa có lượt screening dev trên {req.version}")
        screens = [r for r in screens if r.get("sim_version") == self._sim_version(self.bench_dir(req.version, "dev"))]
        if not screens:
            raise StudioInvalidError("hãy chạy screening mới theo luật đánh giá hiện tại trước khi chạy Final Test")
        if not any(r.get("threshold") == req.threshold for r in screens):
            raise StudioInvalidError("ngưỡng kiểm tra cuối phải bằng ngưỡng của lượt screening dev")
        dev = self._pool(req.version, "dev", req.model_id, req.threshold)
        weak = [s["suite"] for s in dev["suites"] if s["n"] and s["state"] == "weak"]
        if weak:  # như /shelf/final-test của ADR-017: Noise Check (Dev) không đạt thì không dùng bộ giữ riêng
            raise StudioConflictError("2. Noise Check (Dev) không đạt (suite Không đạt: " + ", ".join(weak)
                                      + ") nên không thể chạy Final Test; train lại hoặc chạy thêm trước")
        open_items = [s["suite"] for s in dev["suites"] if s["n"] and s["state"] != "strong"]
        if open_items and len(req.reason.strip()) < 15:
            raise StudioInvalidError(f"còn suite dev chưa Đạt ({', '.join(open_items)}): cần lý do ít nhất 15 ký tự")
        h = hashlib.sha256()
        for f in [test / "manifest.json", *sorted((test / "scenes").glob("*.jsonl"))]:
            h.update(f.read_bytes())
        suites = {f.stem: sum(1 for r in read_jsonl(f) if r.get("feasible"))
                  for f in sorted((test / "scenes").glob("*.jsonl"))}
        suites = {s: n for s, n in suites.items() if n}
        if suites.get(sl.FAULT_BASE):  # fault injection và tư thế vật trên kịch bản cảnh chuẩn của bộ giữ riêng
            suites.update({f: suites[sl.FAULT_BASE] for f in (*sl.FAULT_SUITES, *sl.POSE_SUITES)})
        if not suites:
            raise StudioInvalidError("phần kiểm tra cuối chưa có kịch bản khả thi")
        freeze = {"model_id": req.model_id, "version": req.version, "threshold": req.threshold,
                  "manifest_sha256": h.hexdigest(), "sim_version": self._sim_version(test), "reason": req.reason.strip(),
                  "open_dev_suites": open_items, "user": user, "frozen_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
                  "trial_rule": sl.TRIAL_RULE_VERSION, "train_ranges": self._train_ranges(req.model_id),
                  "train_gap": self._train_gap(req.model_id)}
        if prev is not None:
            freeze["replaces_job_id"] = prev["job_id"]  # liên kết lịch sử; không xóa kết quả trước
        if self._train_ranges(req.model_id):  # spec 009: phần trong khoảng + vùng giữ lại, nhiễu lúc đánh giá
            suites = {s: (n if s in sl.FAULT_SUITES or s in sl.BASELINE_SUITES or s in sl.POSE_SUITES else FINAL_TRIALS)
                      for s, n in suites.items()}
            held = {s: FINAL_TRIALS for s in suites if sl.SUITE_VARY.get(s)}
        else:
            held = None  # không biết khoảng train: chạy cả bộ test như đã lưu, như trước
        out = self._submit_run("final", req.version, "test", req.model_id, req.threshold, suites, {"freeze": freeze},
                               out_suites=held)
        path = self._root() / "results" / sl.TASK / req.version / "test" / "freezes.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as f:
            f.write(json.dumps({**freeze, "job_id": out.id}, ensure_ascii=False) + "\n")
        return out

    # ------------------------------------------------------------------ video eval (lấy mẫu)
    def media(self, version: str, split: str, model_id: str | None) -> ShelfLocalMedia:
        """Các lượt đã quay của checkpoint trên (phiên bản, split), mới nhất trước: ảnh tóm tắt mọi lượt, video lấy mẫu."""
        label = self._label(model_id)
        items: list[ShelfLocalMediaItem] = []
        for run in sorted(self._runs(version, split, label), key=lambda r: r.get("started") or "", reverse=True):
            rows = read_jsonl(self.runs_dir(version, split, label) / "media" / run["run_id"] / "index.jsonl")
            for row in reversed(rows):
                items.append(ShelfLocalMediaItem(
                    run_id=run["run_id"], kind=run.get("kind"), started=run.get("started"),
                    scenario=str(row.get("scenario")), suite=str(row.get("suite")), target=row.get("target"),
                    success=bool(row.get("success")), cls=str(row.get("class") or "other"), stage=row.get("stage"),
                    reason=row.get("reason"), video=row.get("video"), thumb=row.get("thumb"),
                    video_url=row.get("video_url"), thumb_url=row.get("thumb_url")))
        return ShelfLocalMedia(items=items, videos=sum(1 for i in items if i.video), per_class=MEDIA_PER_CLASS,
                               per_success=MEDIA_PER_SUCCESS)

    def media_file(self, version: str, split: str, model_id: str | None, run_id: str, name: str) -> Path:
        """Đường dẫn một file video / ảnh tóm tắt: chỉ file mà index của lượt đó ghi (không đọc đường dẫn tùy ý)."""
        label = self._label(model_id)
        if not MEDIA_NAME.match(name) or not any(r["run_id"] == run_id for r in self._runs(version, split, label)):
            raise LookupError("không có file này")
        folder = self.runs_dir(version, split, label) / "media" / run_id
        listed = {v for row in read_jsonl(folder / "index.jsonl") for v in (row.get("video"), row.get("thumb")) if v}
        path = folder / name
        if name not in listed or not path.is_file():
            raise LookupError("không có file này")
        return path

    def final_test(self, version: str, model_id: str) -> ShelfLocalFinalTest | None:
        attempts = self._final_attempts(version, model_id)
        if not attempts:
            return None
        att = attempts[-1]
        # Keep the previous evidence visible until the replacement records its first trial.
        visible = next((a for a in reversed(attempts) if a["trials"]), att)
        freeze = dict(visible["freeze"])
        can_rerun = self._final_blocker(attempts) is None
        if can_rerun:
            freeze["rerun_reason"] = ("rule_changed" if att["protocol"] != (sl.TRIAL_RULE_VERSION, sl.SIM_REVISION)
                                      else "empty_attempt")
        freeze["showing_previous_result"] = visible is not att
        freeze["result_job_id"] = visible["job_id"]
        res = self._pool(version, "test", model_id, float(freeze["threshold"]), final_attempt=visible)
        res["suites"] = [PooledSuiteResult(**s) for s in res["suites"]]
        res["out_suites"] = [PooledSuiteResult(**s) for s in res["out_suites"]]
        return ShelfLocalFinalTest(freeze=freeze, result=ShelfLocalResult(**res, estimate_s_per_trial=SECONDS_PER_TRIAL),
                                   job_id=att["job_id"], job_status=att["job_status"], trials=att["trials"],
                                   can_rerun=can_rerun)

    def latest_version(self, split: str = "dev") -> str | None:
        """Kịch bản mới nhất (số lớn nhất, không phải bộ số minh hoạ) có split này."""
        return self._latest_version(split)

    def has_final_test(self, version: str, model_id: str) -> bool:
        return any(f.get("model_id") == model_id for f in self._freezes(version))

    def _illustrative(self, version: str) -> bool:
        try:
            m = json.loads((self.bench_dir(version, "dev") / "manifest.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return False
        return bool(m.get("illustrative"))

    def evaluated_models(self) -> dict[str, set[str]]:
        """Checkpoint đã có lượt chạy (bất kỳ split) → các kịch bản; chỉ đọc file, không tính kết quả. Bỏ bộ số minh hoạ."""
        out: dict[str, set[str]] = {}
        base = self._root() / "results" / sl.TASK
        skip = {v.name for v in base.iterdir() if v.is_dir() and self._illustrative(v.name)} if base.is_dir() else set()
        for f in base.glob("*/*/*/runs/*.json") if base.is_dir() else []:
            if f.name.endswith(".used.json"):
                continue
            try:
                run = json.loads(f.read_text(encoding="utf-8"))
            except ValueError:
                continue
            if run.get("model_id") and not run.get("illustrative") and str(run.get("version")) not in skip:
                out.setdefault(run["model_id"], set()).add(str(run.get("version")))
        return out

    def retire_benchmark(self, version: str, user: str | None) -> list[ShelfLocalBenchmark]:
        d = self._root() / "benchmarks" / sl.TASK / version
        if not d.is_dir():
            raise LookupError(f"kịch bản {version} không tồn tại")
        (d / "retired.json").write_text(json.dumps({"user": user, "at": time.strftime("%Y-%m-%dT%H:%M:%S"),
                                                    "why": "kết quả kiểm tra cuối đã dùng để phát triển tiếp"}),
                                        encoding="utf-8")
        return [b for b in self.list_benchmarks() if b.version == version]

    # ------------------------------------------------------------------ train lại (US7)
    def _retrain_dir(self) -> Path:
        return self._root() / "results" / sl.TASK / "retrain"

    def _demos_of(self, dataset_id: str | None) -> int:
        try:
            info = json.loads((self._root() / "datasets" / "lerobot" / str(dataset_id) / "meta" / "info.json")
                              .read_text(encoding="utf-8"))
            return int(info.get("total_episodes") or 50)
        except (OSError, ValueError):
            return 50

    def retrain_proposal(self, version: str, model_id: str, threshold: float) -> RetrainProposal:
        m = self.flow._shelf_model(model_id)
        label = self._label(model_id)
        if not any(r.get("kind") == "screening" for r in self._runs(version, "dev", label)):
            raise LookupError(f"'{model_id}' chưa có lượt screening dev trên {version}")
        res = self._pool(version, "dev", model_id, threshold)
        ranges = self._train_ranges(model_id)
        p = sl.propose_retrain(res, ranges, self._demos_of(getattr(m, "dataset_id", None)))
        return RetrainProposal(parent_model_id=model_id, steps=10000, batch_size=8, **p)

    def submit_retrain(self, req: RetrainRequest) -> RetrainPlan:
        parent = self.flow._shelf_model(req.parent_model_id)  # FR3 + có trên máy + qua cổng 1
        return self._plan(req.name, req.ranges, req.demos, req.steps, req.batch_size,
                          getattr(parent, "model_type", None) or "act", req.parent_model_id, "retrain", req.lr, req.seed,
                          init=req.parent_model_id if req.from_checkpoint else None)

    def submit_train_plan(self, req: ShelfLocalTrainRequest) -> RetrainPlan:
        """Train model mới (US9): như train lại nhưng không có checkpoint cha (ACT từ đầu, SmolVLA từ base)."""
        return self._plan(req.name, req.ranges, req.demos, req.steps, req.batch_size, req.model_type, None, "train",
                          req.lr, req.seed)

    # ------------------------------------------------------------------ kho dữ liệu cố định (US9, FR-038)
    def _pool_raw(self) -> Path:
        return self._root() / "datasets" / "raw" / POOL_DS

    def _pool_index(self) -> dict[str, Any] | None:
        try:
            return json.loads((self._pool_raw() / "pool_index.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None

    def _pool_job(self) -> dict[str, Any] | None:
        with self.paths.session() as con:
            return one(con, "SELECT id, status, params FROM job WHERE type='generate' AND "
                            "json_extract(params, '$.dataset')=? ORDER BY id DESC LIMIT 1", (POOL_DS,))

    def pool_status(self) -> ShelfLocalPool:
        raw, index, job = self._pool_raw(), self._pool_index(), self._pool_job()
        recorded = len(list(raw.glob("episode_*.npz"))) if raw.is_dir() else 0
        target = (json.loads(job["params"] or "{}").get("episodes") if job else None)
        if index:
            status = "ready"
        elif job and job["status"] in ("queued", "running"):
            status = "building"
        elif job:
            status = "failed"
        else:
            status = "missing"
        episodes = [{"file": e["file"], "scope": e.get("scope") or {}} for e in (index or {}).get("per_episode", [])
                    if e.get("file")]
        return ShelfLocalPool(status=status, job_id=job["id"] if job else None, target=target or None,
                              recorded=recorded, band=list(sl.POOL_BAND), episodes=episodes,
                              groups=(index or {}).get("groups", {}))

    def submit_pool(self, req: ShelfLocalPoolRequest) -> FlowJobSubmitted:
        """Sinh kho một lần: mọi nhóm 10–90, chỉ ghi dữ liệu thô + chỉ mục (không chuyển LeRobot). Kho đã có thì không sinh
        lại (cố định); job trước bị dừng thì chạy tiếp từ seed đã thử."""
        if self._pool_index():
            raise StudioConflictError("kho dữ liệu đã có và cố định; không sinh lại")
        py, isaac, pipeline = self.flow._train_python(), self.flow._isaac(), self.flow._script(PIPELINE_SCRIPT)
        self.flow._script(SIM_SCRIPT)
        self.flow._no_running("generate", "dataset", POOL_DS)
        root, raw = self._root(), self._pool_raw()
        stems = [int(f.stem.split("_")[-1]) for f in raw.glob("episode_*.npz")] if raw.is_dir() else []
        if stems:
            seed_base = min(stems) // GEN_BLOCK * GEN_BLOCK  # chạy tiếp khối cũ
        else:
            free = [b for b in GEN_SLOTS["train"] if b // GEN_BLOCK not in self._gen_used_blocks(root)]
            if not free:
                raise StudioConflictError("dải seed train của tác vụ đã dùng hết khối")
            seed_base = free[0]
        band = {g: list(sl.POOL_BAND) for g in ("visual", "spatial", "geometry", "physical")}
        cmd = [str(py), "-u", str(pipeline), "--isaac", str(isaac), "--raw", str(raw),
               "--out", str(root / "datasets" / "lerobot" / POOL_DS), "--repo-id", f"local/{POOL_DS}",
               "--demos", str(req.demos), "--max-attempts", str(req.demos * 3), "--seed-base", str(seed_base),
               "--ranges", json.dumps(band, separators=(",", ":")), "--no-convert"]
        params = {"set": "pool", "task_id": sl.TASK, "episodes": req.demos, "seed_range": "train",
                  "seed_base": seed_base, "randomize": True, "ranges": band, "preset": "pool", "dataset": POOL_DS,
                  "result": f"datasets/raw/{POOL_DS}", "instance_role": self.flow.device.instance_role}
        jid = self.jobs.submit("generate", "pool", cmd, params, gpu=True)
        return FlowJobSubmitted(id=jid, name="pool", result=f"datasets/raw/{POOL_DS}")

    def _latest_version(self, split: str) -> str | None:
        base = self._root() / "benchmarks" / sl.TASK
        found = [d.parent.name for d in base.glob(f"*/{split}") if (d / "manifest.json").is_file()
                 and not json.loads((d / "manifest.json").read_text(encoding="utf-8")).get("illustrative")]             if base.is_dir() else []  # bộ số minh hoạ (v900) không làm kho validation
        found = [v for v in found if v[1:].isdigit()]
        return max(found, key=lambda v: int(v[1:])) if found else None

    # ------------------------------------------------------------------ lọc DR lúc huấn luyện
    def episode_scopes(self, dataset_id: str) -> tuple[list[dict[str, Any] | None] | None, str | None]:
        """Giá trị DR từng episode của dataset: `meta/episode_scope.jsonl` nếu có; không thì suy từ `meta/selection.json`
        (episode i = files[i]) + `pool_index.json` của kho. Không có cả hai → (None, None): dataset không lọc được."""
        meta = self._root() / "datasets" / "lerobot" / dataset_id / "meta"
        direct = meta / "episode_scope.jsonl"
        if direct.is_file():
            rows = sorted(read_jsonl(direct), key=lambda r: int(r.get("episode_index", 0)))
            return [r.get("scope") for r in rows], "episode_scope.jsonl"
        sel_file = meta / "selection.json"
        if not sel_file.is_file():
            return None, None
        sel = json.loads(sel_file.read_text(encoding="utf-8"))
        index = self._pool_index()
        if not index or not sel.get("files"):
            return None, None
        return sl.episode_scopes(sel["files"], index.get("per_episode") or []), "selection.json + pool_index.json"

    def _validation_size(self, req: FilterPreviewRequest, pool: int, filtered: bool) -> tuple[int | None, int]:
        """(episode train, episode chấm val loss) như job train sẽ dùng: bộ đi cùng thì đếm episode của bộ đó; giữ lại thì
        `holdout_episodes` trên chính các episode được train (sau lọc DR / lấy N demo)."""
        if not filtered:
            with self.paths.session() as con:
                pool = int((one(con, "SELECT episodes FROM dataset WHERE id=?", (req.dataset_id,)) or {}).get("episodes") or 0)
        if req.demos is not None:
            pool = min(pool, int(req.demos))
        if req.validation_dataset_id:
            with self.paths.session() as con:
                row = one(con, "SELECT episodes FROM dataset WHERE id=?", (req.validation_dataset_id,)) or {}
            return pool, int(row.get("episodes") or 0)
        if req.validation_holdout:
            k = len(holdout_episodes(pool, req.validation_holdout))
            return pool - k, k
        return pool, 0

    def filter_preview(self, req: FilterPreviewRequest) -> FilterPreview:
        """Bộ lọc DR ở bước Huấn luyện: số episode của dataset khớp khoảng, số kịch bản validation khả thi trong khoảng
        mỗi suite (cảnh báo suite dưới 20), bộ giữ riêng. Chỉ đọc."""
        filtering = req.ranges is not None
        ranges = sl.filter_ranges(req.ranges) if filtering else {}
        gap = sl.default_gap(ranges, req.gap)
        errors, range_warnings = sl.check_filter_ranges(ranges, gap) if filtering else ([], [])
        scopes, source = self.episode_scopes(req.dataset_id)
        warnings = list(errors)
        total = known = avail = 0
        episodes: list[int] | None = None
        if not filtering:
            pass  # chỉ xem lấy mẫu theo khâu trên cả dataset
        elif scopes is None:
            warnings.append(f"dataset '{req.dataset_id}' không lưu giá trị DR từng episode: không lọc được, chỉ train cả dataset")
        else:
            f = sl.filter_episodes(scopes, ranges)
            total, known, avail = f["total"], f["known"], f["available"]
            episodes = f["episodes"]
            if req.demos is not None and req.demos > avail:
                warnings.append(f"dataset chỉ có {avail} episode trong khoảng đã chọn; giảm số demo hoặc nới khoảng")
            if avail == 0:
                warnings.append("không còn episode nào trong khoảng đã chọn")
        version = req.version or self._latest_version("dev")
        val = {"by_suite": {}, "short": [], "target": sl.VAL_TARGET}
        classes: dict[str, Any] = {"by_suite": {}, "ood_short": [], "seed_overlap": 0}
        test: dict[str, int] = {}
        seeds = self.training_seeds(req.dataset_id)
        if version:
            dev, tst = self.bench_dir(version, "dev"), self.bench_dir(version, "test")
            scenes = {s: read_jsonl(dev / "scenes" / f"{s}.jsonl") for s in SUPPORTED}
            if seeds:  # FR-003a: kịch bản trùng seed train không dùng làm validation
                scenes = {s: [x for x in xs if not sl.seed_overlaps(x, seeds)] for s, xs in scenes.items()}
            val = sl.validation_counts(
                {s: [x for x in xs if not ranges or sl.scene_class(x.get("scope"), ranges, gap) == "in"]
                 for s, xs in scenes.items()}, ranges or None)
            classes = sl.validation_classes({s: read_jsonl(dev / "scenes" / f"{s}.jsonl") for s in SUPPORTED},
                                            ranges or None, gap, exclude_seeds=seeds)
            test = {s: sum(1 for x in read_jsonl(tst / "scenes" / f"{s}.jsonl") if x.get("feasible")) for s in SUPPORTED}
        else:
            warnings.append("chưa có kịch bản dev làm kho validation")
        # Số kịch bản dev theo suite vẫn trả về (Noise Check dùng), nhưng không cảnh báo ở bước train: validation của job
        # train là val loss trên episode (bộ đi cùng / phần giữ lại), không theo suite. Chỉ cảnh báo khi phần đó quá nhỏ.
        train_n, val_n = self._validation_size(req, total if not filtering else avail, filtering and scopes is not None)
        if val_n == 0:
            warnings.append("không có episode validation: train xong không có val loss để chọn checkpoint (chọn bộ "
                            "validation đi cùng, hoặc để form giữ lại một phần episode)")
        elif train_n and val_n / train_n < VAL_MIN_SHARE:
            warnings.append(f"validation chỉ có {val_n} episode, bằng {val_n / train_n:.0%} số episode train ({train_n}); "
                            f"nên ít nhất {VAL_MIN_SHARE:.0%} để val loss đáng tin".replace(".", ","))
        phases = self._phases_preview(req, episodes)
        ok = (not filtering and phases is not None and not phases.get("error")) or (
            filtering and scopes is not None and not errors and avail > 0 and (req.demos is None or req.demos <= avail))
        return FilterPreview(dataset_id=req.dataset_id, has_dr=scopes is not None, dr_source=source, ranges=ranges,
                             range_errors=errors, total=total, known=known, available=avail, demos=req.demos, ok=ok,
                             val_version=version, val_target=val["target"], val_by_suite=val["by_suite"],
                             val_short=val["short"] if filtering else [], test_by_suite=test, warnings=warnings,
                             gap=gap, ood_space=sl.ood_space(ranges, gap) if filtering and not errors else {},
                             train_episodes=train_n, val_episodes=val_n,
                             range_warnings=range_warnings,
                             val_classes={s: ClassCounts(**c) for s, c in classes["by_suite"].items()},
                             ood_short=classes["ood_short"] if filtering else [],
                             seed_overlap=classes["seed_overlap"], phases=phases)

    def _dataset_dir(self, dataset_id: str) -> Path:
        return self._root() / "datasets" / "lerobot" / dataset_id

    def _phase_cache(self) -> Path:
        return self._root() / "cache" / "phases"

    def _phases_preview(self, req: FilterPreviewRequest, episodes: list[int] | None) -> dict[str, Any] | None:
        """Khối `phases` của preview (spec 009 US2): phân khâu dataset (trên các episode qua bộ lọc DR nếu có lọc) và, khi
        có `phase_sampling`, k / lead-in / tỉ lệ sau khi tăng / cảnh báo số lượt. None khi dataset không có data."""
        from src.services import shelf_local_phases as ph

        d = self._dataset_dir(req.dataset_id)
        if not phase_capable(req.dataset_id) or not (d / "meta" / "info.json").is_file() or not (d / "data").is_dir():
            return None
        try:
            seg = ph.segment(d, self._phase_cache())
        except (OSError, ValueError) as e:
            return {"method": ph.METHOD, "error": f"không phân khâu được: {e}"}
        out = ph.summary(seg, episodes)
        ps = req.phase_sampling
        if ps is not None:
            try:
                chunk = self.jobs.chunk_size_for(ps.model_type or "act", ps.init_model_id)
                out["sampling"] = ph.sampling_plan(seg, episodes, dict(ps.targets), chunk, ps.steps, ps.batch_size)
                out["sampling"].pop("episodes", None)  # trọng số từng episode chỉ ghi vào phase_plan.json
            except ValueError as e:
                out["sampling"] = {"error": str(e)}
        return out

    def submit_dataset(self, req: ShelfLocalDatasetRequest) -> FlowJobSubmitted:
        """Bước Chuẩn bị (FR-038): lọc kho + lấy mẫu thành dataset train `shelf_local_<name>` (không tách validation: validation
        là screening sau train)."""
        seed = int(req.seed) if req.seed is not None else random.randrange(1_000_000)
        jid, sel = self._submit_select(req.name, req.ranges, req.demos, seed, val_ratio=0.0)
        return FlowJobSubmitted(id=jid, name=req.name, result=f"datasets/lerobot/{sel['train_set']}")

    def submit_train_job(self, req: ShelfLocalTrainJobRequest, owner_email: str | None = None) -> int:
        """Bước Huấn luyện như route train cũ, thêm learning rate / lưu checkpoint (mọi dataset), lọc DR (dataset có giá trị
        DR từng episode) và lấy mẫu theo khâu (dataset Franka: khâu tách theo lệnh kẹp `action[7]`)."""
        if req.filter is not None and req.filter.phase_sampling is not None and not phase_capable(req.dataset_id):
            raise StudioInvalidError("lấy mẫu theo khâu chỉ dùng cho dataset tay Franka (khâu tách theo lệnh kẹp)")
        extra = {k: getattr(req, k) for k in ("init_model_id", "validation_dataset_id", "validation_holdout", "lr",
                                          "save_freq", "mode_id", "modules", "params") if getattr(req, k) is not None}
        if req.target == "colab":  # Colab: job chờ worker nhận
            extra["target"] = "colab"
        else:  # "runner" ("local" là tên cũ): như POST /api/jobs/train — chủ job và runner được chỉ định
            runner_extra = {k: v for k, v in (("owner_email", owner_email), ("runner_id", req.runner_id)) if v}
            if runner_extra:
                extra["extra_params"] = runner_extra
        episodes: list[int] | None = None
        if req.filter is not None and req.filter.ranges is not None:  # lọc DR lúc train: khoảng thành khoảng huấn luyện
            ranges = sl.filter_ranges(req.filter.ranges)
            gap = sl.default_gap(ranges, req.filter.gap)
            errors, warnings = sl.check_filter_ranges(ranges, gap)
            if errors:
                raise StudioInvalidError("; ".join(errors))
            scopes, source = self.episode_scopes(req.dataset_id)
            if scopes is None:
                raise StudioInvalidError(f"dataset '{req.dataset_id}' không lưu giá trị DR từng episode: không lọc được")
            try:
                f = sl.filter_episodes(scopes, ranges, req.filter.demos, req.filter.seed)
            except ValueError as e:
                raise StudioInvalidError(str(e)) from e
            episodes = f["episodes"]
            extra["episodes"] = episodes
            extra.setdefault("extra_params", {})["filter"] = {"ranges": ranges, "demos": req.filter.demos, "seed": req.filter.seed,
                                                "available": f["available"], "episodes": len(f["episodes"]),
                                                "total": f["total"], "source": source, "gap": gap,
                                                "ood_space": sl.ood_space(ranges, gap), "warnings": warnings}
        if req.filter is not None and req.filter.phase_sampling is not None:  # spec 009 US2: số tính lại ở server
            from src.services import shelf_local_phases as ph

            d = self._dataset_dir(req.dataset_id)
            try:
                seg = ph.segment(d, self._phase_cache())
                chunk = self.jobs.chunk_size_for(req.model_type, req.init_model_id)
                plan = ph.sampling_plan(seg, episodes, dict(req.filter.phase_sampling.targets), chunk, req.steps,
                                        req.batch_size, seed=req.filter.seed)
            except (OSError, ValueError) as e:
                raise StudioInvalidError(f"lấy mẫu theo khâu: {e}") from e
            ep = extra.setdefault("extra_params", {})
            ep["phase_sampling"] = {"enabled": True, "method": seg["method"], "dataset_id": req.dataset_id,
                                    **{k: v for k, v in plan.items()}}
        return self.jobs.submit_train(req.dataset_id, req.model_type, req.steps, req.batch_size, req.run_name, **extra)

    # ------------------------------------------------------------------ so sánh / cải thiện (ADR-017, bản shelf-local)
    def _labels(self, version: str) -> list[str]:
        d = self._root() / "results" / sl.TASK / version / "dev"
        return sorted(p.name for p in d.iterdir() if p.is_dir() and (p / "runs").is_dir()) if d.is_dir() else []

    def _model_of_label(self, label: str) -> str:
        run, _, step = label.rpartition("_")
        return f"{run}/{step}" if run and step.isdigit() else label

    def compare(self, version: str, threshold: float, priority: str) -> ShelfLocalCompare:
        """Mọi checkpoint đã screening trên bộ dev `version`: chỉ số nghiệp vụ, biên Pareto, đề xuất theo ưu tiên (luật
        `shelf_eval.compare_runs`). Chỉ đọc split dev."""
        from src.services import shelf_eval as se

        rows = []
        for label in self._labels(version):
            if label == "expert":
                continue
            model_id = self._model_of_label(label)
            res = self._pool(version, "dev", model_id, threshold)
            if not any(s["n"] for s in res["suites"]) or res.get("illustrative"):
                continue
            used = [s for s in res["suites"] if s["n"]]
            m = res["metrics"]
            is_base = label in BASELINE_MODELS
            d = label if is_base else self.repository_model(model_id)
            rows.append({"label": model_id, "model_id": model_id, "model_type": d, "is_baseline": is_base,
                         "parent_model_id": self.parent_of(model_id), "train_ranges": res["key"].get("train_ranges"),
                         "passed": sum(1 for s in used if s["state"] == "strong"), "supported": len(used),
                         "outcome": "fail" if any(s["state"] == "weak" for s in used) else
                         "inconclusive" if any(s["state"] in ("needs_more", "incomplete") for s in used) else "pass",
                         "progress": res.get("progress"), **m})
        out = se.compare_runs(rows, priority=priority)
        keep = set(BusinessMetrics.model_fields)
        by_id = {r["model_id"]: r for r in out["rows"]}

        def _delta(row: dict[str, Any], base_id: str) -> dict[str, float | int | None] | None:
            base = by_id.get(base_id)
            if not base or row.get("is_baseline"):
                return None
            out_d: dict[str, float | int | None] = {}
            for k, digits in (("nominal_rate", 4), ("perturbed_rate", 4), ("overall_rate", 4), ("infer_ms_p95", 2)):
                rv, bv = row.get(k), base.get(k)
                out_d[k] = None if (rv is None or bv is None) else round(rv - bv, digits)
            return out_d

        return ShelfLocalCompare(
            version=version, threshold=threshold, priority=priority, recommended=out["recommended"], rule=out["rule"],
            rows=[CompareRow(model_id=r["model_id"], model_type=r["model_type"],
                             is_baseline=bool(r.get("is_baseline")), parent_model_id=r["parent_model_id"],
                             train_ranges=r["train_ranges"], passed=r["passed"], supported=r["supported"],
                             outcome=r["outcome"], metrics=BusinessMetrics(**{k: r.get(k) for k in keep if k in r}),
                             progress=r.get("progress"), pareto_speed=r["pareto_speed"], pareto_vram=r["pareto_vram"],
                             vs_classic_bt=_delta(r, "classic_bt"), vs_hybrid_bt=_delta(r, "hybrid_bt"))
                  for r in out["rows"]])

    def repository_model(self, model_id: str) -> str | None:
        d = self.flow.repository.get_model(model_id)
        return getattr(d.model, "model_type", None) if d else None

    def failures(self, version: str, model_id: str) -> ShelfLocalFailures:
        """Trial thất bại (bản ghi sau cùng mỗi kịch bản) của checkpoint trên split dev, kèm lớp lỗi FC01–FC08 và nhãn
        trong / ngoài khoảng huấn luyện: nguyên liệu cho bước Cải thiện."""
        label = self._label(model_id)
        latest: dict[str, dict[str, Any]] = {}
        for r in sorted(self._runs(version, "dev", label), key=lambda r: r.get("started") or ""):
            for t in self._trials(version, "dev", label, r["run_id"]):
                if t.get("scenario") and t.get("stage") != "refused":
                    latest[t["scenario"]] = t
        if not latest:
            raise LookupError(f"chưa có lượt screening (dev) cho '{model_id}' trên {version}")
        ranges = self._train_ranges(model_id)
        gap = self._train_gap(model_id)
        failed = [t for t in latest.values() if not t.get("success")]
        counts: dict[str, int] = {}
        trials = []
        for t in failed:
            fcs = [k for k, v in (t.get("fc") or {}).items() if v]
            for k in fcs:
                counts[k] = counts.get(k, 0) + 1
            trials.append(FailedTrial(scenario=t["scenario"], suite=t.get("suite", ""), target=t.get("target"),
                                      stage=t.get("stage"), fc=sorted(fcs), scope=t.get("scope") or {},
                                      label=sl.label_scenario(t.get("scope"), ranges, "dev", gap)))
        return ShelfLocalFailures(version=version, model_id=model_id, total=len(latest), failed=len(failed),
                                  fc_counts=dict(sorted(counts.items())),
                                  trials=sorted(trials, key=lambda x: (x.suite, x.scenario)))

    def improve_ranges(self, req: ImproveRangesRequest) -> ImproveRanges:
        """Khoảng lọc từ các kịch bản lỗi đã chọn (ADR-017 "tuyển cảnh", nhưng lọc dữ liệu đã sinh thay vì sinh mới):
        điền sẵn vào bộ lọc DR ở bước Huấn luyện, train tiếp từ checkpoint. Kịch bản dev chỉ dùng để tính khoảng."""
        bench = self.bench_dir(req.version, "dev")
        want = set(req.scenario_ids)
        scenes = [x for f in sorted((bench / "scenes").glob("*.jsonl")) for x in read_jsonl(f) if x.get("id") in want]
        if not scenes:
            raise StudioInvalidError("không tìm thấy kịch bản đã chọn trong bộ dev " + req.version)
        d = self.flow.repository.get_model(req.model_id)
        return ImproveRanges(selected=len(scenes), ranges=sl.improve_ranges(scenes),
                             dataset_id=getattr(d.model, "dataset_id", None) if d else None,
                             note="khoảng = [nhỏ nhất − 10, lớn nhất + 10] của giá trị khác cảnh chuẩn, kẹp trong 10–90")

    def _submit_select(self, name: str, ranges: dict[str, list[float]], demos: int, seed: int,
                       val_ratio: float = sl.VAL_RATIO) -> tuple[int, dict]:
        index = self._pool_index()
        if not index:
            raise LookupError("kho dữ liệu chưa sẵn sàng: sinh kho trước (trang Train)")
        errors = check_ranges({g: (float(v[0]), float(v[1])) for g, v in ranges.items()})
        if errors:
            raise StudioInvalidError("phạm vi không hợp lệ: " + "; ".join(errors))
        root = self._root()
        train_set, val_set = f"shelf_local_{name}", f"shelf_local_{name}val"
        for ds in (train_set, val_set) if val_ratio > 0 else (train_set,):
            if (root / "datasets" / "lerobot" / ds).exists():
                raise StudioConflictError(f"dataset {ds} đã có; chọn tên khác (app không ghi đè dữ liệu cũ)")
        try:
            sel = sl.select_from_pool(index.get("per_episode", []), ranges, demos, seed, val_ratio)
        except ValueError as exc:
            raise StudioInvalidError(str(exc)) from exc
        sel.update(pool=POOL_DS, ranges=ranges, train_set=train_set, val_set=val_set)
        d = self._root() / "results" / sl.TASK / "selections"
        d.mkdir(parents=True, exist_ok=True)
        f = d / f"{name}.json"
        f.write_text(json.dumps(sel, indent=1), encoding="utf-8")
        cmd = [str(self.flow._train_python()), "-u", str(self.flow._script(SELECT_SCRIPT)), "--pool",
               str(self._pool_raw()), "--selection", str(f), "--root", str(root)]
        params = {"set": name, "task_id": sl.TASK, "episodes": demos, "preset": "select", "dataset": train_set,
                  "ranges": ranges, "seed": seed, "result": f"datasets/lerobot/{train_set}"}
        return self.jobs.submit("generate", name, cmd, params, gpu=False), sel

    def _plan(self, name: str, ranges: dict[str, list[float]], demos: int, steps: int, batch_size: int,
              model_type: str, parent: str | None, preset: str, lr: float | None = None,
              seed: int | None = None, init: str | None = None) -> RetrainPlan:
        seed = int(seed) if seed is not None else random.randrange(1_000_000)
        jid, sel = self._submit_select(name, ranges, demos, seed)
        plan_id = time.strftime("%Y%m%d-%H%M%S") + f"-{name}"
        plan = {"plan_id": plan_id, "parent_model_id": parent, "model_type": model_type,
                "run_name": f"{preset}_{name}", "model_id": None, "lr": lr, "seed": seed, "init_model_id": init,
                "available": sel["available"], "ranges_new": ranges, "demos": demos,
                "steps": steps, "batch_size": batch_size, "train_set": sel["train_set"], "val_set": sel["val_set"],
                "jobs": {"select": jid, "train": None}, "status": "generating"}
        d = self._retrain_dir()
        d.mkdir(parents=True, exist_ok=True)
        (d / f"{plan_id}.json").write_text(json.dumps(plan, indent=1), encoding="utf-8")
        return RetrainPlan(**plan)

    def _plans(self) -> list[dict[str, Any]]:
        d = self._retrain_dir()
        out = []
        for f in sorted(d.glob("*.json"), reverse=True) if d.is_dir() else []:
            try:
                out.append(json.loads(f.read_text(encoding="utf-8")))
            except ValueError:
                continue
        return out

    def list_plans(self) -> list[RetrainPlan]:
        """Mọi kế hoạch train / train lại, mới nhất trước (trạng thái tiến theo bảng `job`)."""
        return [self.retrain_plan(p["plan_id"]) for p in self._plans()]

    def _job_status(self, jid: int | None) -> str | None:
        if jid is None:
            return None
        with self.paths.session() as con:
            row = one(con, "SELECT status FROM job WHERE id=?", (jid,))
        return row["status"] if row else None

    def advance_retrain(self, plan: dict[str, Any]) -> dict[str, Any]:
        """Một bước của vòng train lại, theo trạng thái job đọc từ bảng `job` (chỉ đọc). Gọi lại nhiều lần không xếp trùng."""
        if plan["status"] in ("done", "failed"):
            return plan
        jobs = plan["jobs"]
        if plan["status"] == "generating":
            st = [self._job_status(jobs[k]) for k in ("select", "generate_train", "generate_val") if jobs.get(k)]
            if any(x in ("failed", "cancelled") for x in st):
                plan.update(status="failed", note="một job sinh dữ liệu không thành công; không train")
            elif all(x == "succeeded" for x in st) and jobs.get("train") is None:
                mtype = plan.get("model_type")
                if not mtype:  # kế hoạch cũ (trước US9): loại model lấy từ checkpoint cha
                    mtype = self.flow.repository.get_model(plan["parent_model_id"]).model.model_type or "act"
                run = plan.get("run_name") or f"retrain_{plan['plan_id']}"
                extra = {"lr": plan["lr"]} if plan.get("lr") is not None else {}
                jid = self.jobs.submit_train(plan["train_set"], mtype, plan["steps"], plan["batch_size"], run,
                                             init_model_id=plan.get("init_model_id", plan.get("parent_model_id")),
                                             validation_dataset_id=plan["val_set"], **extra)
                plan.update(run_name=run, model_type=mtype)
                jobs["train"] = jid
                plan["status"] = "training"
        elif plan["status"] == "training":
            st = self._job_status(jobs.get("train"))
            if st == "succeeded":
                plan.update(status="done", model_id=f"{plan['run_name']}/{int(plan['steps']):06d}")
            elif st in ("failed", "cancelled"):
                plan.update(status="failed", note="job train không thành công")
        return plan

    def _save_plan(self, plan: dict[str, Any]) -> None:
        (self._retrain_dir() / f"{plan['plan_id']}.json").write_text(json.dumps(plan, indent=1), encoding="utf-8")

    def retrain_plan(self, plan_id: str) -> RetrainPlan:
        f = self._retrain_dir() / f"{plan_id}.json"
        if not f.is_file():
            raise LookupError(f"không có kế hoạch train lại {plan_id}")
        plan = self.advance_retrain(json.loads(f.read_text(encoding="utf-8")))
        self._save_plan(plan)
        return RetrainPlan(**plan)

    def tick(self) -> None:
        """Một vòng của bộ theo dõi: tiến mọi kế hoạch đang chạy; lỗi ở một kế hoạch không chặn kế hoạch khác."""
        d = self._retrain_dir()
        for f in sorted(d.glob("*.json")) if d.is_dir() else []:
            try:
                plan = json.loads(f.read_text(encoding="utf-8"))
                if plan.get("status") in ("generating", "training"):
                    before = json.dumps(plan, sort_keys=True)
                    plan = self.advance_retrain(plan)
                    if json.dumps(plan, sort_keys=True) != before:
                        self._save_plan(plan)
            except Exception:  # noqa: BLE001 - bộ theo dõi không được chết vì một kế hoạch hỏng
                log.exception("retrain plan %s", f.name)


class RetrainWatcher:
    """Luồng nền mỗi `interval` giây gọi `ShelfLocalJobs.tick()` (research R13); không sửa `StudioJobs`."""

    def __init__(self, svc: ShelfLocalJobs, interval: float = 30.0):
        self.svc, self.interval = svc, interval
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        if self._thread is None:
            self._thread = threading.Thread(target=self._run, name="shelf-local-retrain", daemon=True)
            self._thread.start()

    def stop(self) -> None:
        self._stop.set()

    def _run(self) -> None:
        while not self._stop.wait(self.interval):
            try:
                self.svc.tick()
            except Exception:  # noqa: BLE001
                log.exception("retrain watcher")

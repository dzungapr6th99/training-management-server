"""Dịch vụ đánh giá theo protocol cho API (spec 003, contracts/api.md): xem protocol, ước lượng, gửi job, đọc báo cáo.

Kiểm ngay lúc gửi (không cần GPU, sai thì 400 và không lưu job — như kiểm đầu vào của job train): protocol không có lỗi,
model có và khớp robot của task (số chiều, camera), có Python train và Python của Isaac, ước lượng trong ngân sách. Đạt
thì ghi `plan.json` dưới `<STUDIO_DATA_ROOT>/results/evalproto/<report_id>/` và đưa job `type = "eval"` vào cùng hàng
chờ GPU với job train; job chạy `src/services/eval_runner.py` bằng Python của backend.
"""

from __future__ import annotations

import json
import re
import sys
import time
from pathlib import Path

from src.models.eval_protocol import (
    EvalEstimate,
    EvalJobRequest,
    EvalJobSubmitted,
    EvalReport,
    EvalReportSummary,
    FactorView,
    LevelEstimate,
    Protocol,
    ProtocolDetail,
    ProtocolSummary,
)
from src.models.review import Gate1Checker
from src.models.training import StudioConflictError, StudioInvalidError, StudioUnavailableError
from src.services.eval_protocol import (
    ProtocolNotFoundError,
    bands,
    estimate,
    list_protocols,
    load_protocol,
    runnable,
    suites,
    supported,
    validate,
)
from src.services.eval_reports import summarize, to_markdown
from src.services.eval_runner import build_plan
from src.services.studio_db import StudioPaths, one
from src.services.studio_registry import TASKS

RUNNER = Path(__file__).resolve().parent / "eval_runner.py"
# Sim demo của feature (bản sao chưa đồng nhất, specs/003-eval-protocol/demo-warnings.md). Script sim tìm trong thư mục
# STUDIO_SIM_SCRIPTS_DIR trước (đặt thư mục sim giả của test ở đó để chạy không Isaac), không có thì tìm ở đây.
DEMO_SIM_DIR = Path(__file__).resolve().parent / "sim"
WHY_LEVELS = (
    "Sàng lọc (20 lần thử mỗi suite, mọi suite) để tìm mảng yếu: nhanh nhưng khoảng tin cậy rộng, chưa đủ để kết luận "
    "được. Xác nhận (81 lần thử cho suite chuẩn và các suite chọn) để kết luận được, tốn giờ GPU hơn. Chọn mức là "
    "quyết định của người duyệt, người đọc báo cáo cuối cùng để quyết định có chạy trên phần cứng."
)
SAFE_ID = re.compile(r"[^A-Za-z0-9_.-]+")
FINISHED_JOB = frozenset({"succeeded", "failed", "cancelled", "interrupted"})


class EvalProtocolService:
    def __init__(self, paths: StudioPaths, jobs, repository, metadata, *, protocols_dir: Path | None = None,
                 isaac_python: Path | None = None, scripts_dir: Path | None = None, budget_hours: float = 24.0,
                 gate1: Gate1Checker | None = None, test_seed: int | None = None):
        """`gate1`: checker cổng 1 dùng chung với màn Review (spec 004, X12); `src/main.py` luôn truyền vào.
        `test_seed`: seed đầu bộ test của lab (`STUDIO_TEST_SEED_BASE`, ADR-015); None = seed trong protocol."""
        self.paths, self.jobs, self.repository, self.metadata = paths, jobs, repository, metadata
        self.protocols_dir, self.isaac_python, self.scripts_dir = protocols_dir, isaac_python, scripts_dir
        self.budget_hours = budget_hours
        self.gate1 = gate1
        self.test_seed = test_seed

    # -------------------------------------------------------------- protocol
    def _protocol(self, task_id: str) -> Protocol:
        try:
            return load_protocol(task_id, self.protocols_dir)
        except ProtocolNotFoundError as exc:
            raise LookupError(str(exc)) from exc

    def _model(self, model_id: str):
        d = self.repository.get_model(model_id)
        return None if d is None else d.model

    @staticmethod
    def _uses_language(model) -> bool:
        return (getattr(model, "model_type", None) or "").lower() != "act"

    def list_protocols(self) -> list[ProtocolSummary]:
        out = []
        for p in list_protocols(self.protocols_dir):
            out.append(ProtocolSummary(task_id=p.task_id, version=p.version,
                                       valid=not any(i.level == "error" for i in validate(p)),
                                       n_factors=len(p.factors), n_suites=len(suites(p))))
        return out

    def protocol_detail(self, task_id: str, model_id: str | None = None) -> ProtocolDetail:
        p = self._protocol(task_id)
        uses = True
        if model_id:
            m = self._model(model_id)
            if m is None:
                raise LookupError(f"model '{model_id}' không tồn tại")
            uses = self._uses_language(m)
        issues = validate(p)
        return ProtocolDetail(
            task_id=p.task_id, version=p.version, sim=p.sim, valid=not any(i.level == "error" for i in issues),
            uses_language=uses, factors=[FactorView(factor=f, band=bands(f), supported=supported(p, f)) for f in p.factors],
            categorical_suites=p.categorical_suites, issues=issues, suites=suites(p, uses))

    def estimate(self, task_id: str, model_id: str | None, confirm_suites: list[str]) -> EvalEstimate:
        p = self._protocol(task_id)
        uses = self._uses_language(self._model(model_id)) if model_id and self._model(model_id) else True
        ss = suites(p, uses)
        names = {s.name for s in runnable(ss)}
        unknown = [s for s in confirm_suites if s not in names]
        if unknown:
            raise StudioInvalidError(f"suite không có hoặc không chạy được: {', '.join(unknown)}")
        levels = {}
        for lv in ("screening", "confirm"):
            e = estimate(p, ss, lv, confirm_suites)
            levels[lv] = LevelEstimate(**e, within_budget=e["hours"] <= self.budget_hours)
        e = p.estimate
        basis = (f"{e.episode_wall_s:g} s / episode, khởi động sim {e.sim_start_s:g} s mỗi suite, server "
                 f"{e.server_start_s:g} s ({'đã đo' if e.measured else 'chưa đo, đề xuất'}; protocol v{p.version})")
        return EvalEstimate(task_id=task_id, model_id=model_id, budget_hours=self.budget_hours, levels=levels,
                            basis=basis, why_levels=WHY_LEVELS)

    # -------------------------------------------------------------- gửi job
    def _check_model_fits_task(self, model, task_id: str) -> None:
        robot_id = TASKS[task_id]["robot_id"]
        robot = self.metadata.get_robot(robot_id)
        problems = []
        if robot is None:
            raise StudioInvalidError(f"robot '{robot_id}' của task không có trong chỉ mục")
        for dim in ("state_dim", "action_dim"):
            mv, rv = getattr(model, dim, None), getattr(robot, dim, None)
            if mv is not None and rv is not None and mv != rv:
                problems.append(f"{dim} model {mv} ≠ robot {rv}")
        if model.cameras and robot.cameras and sorted(model.cameras) != sorted(robot.cameras):
            problems.append(f"camera model {model.cameras} ≠ robot {robot.cameras}")
        if problems:
            raise StudioInvalidError(f"model không khớp robot '{robot_id}' của task {task_id}: {'; '.join(problems)}")

    def submit(self, req: EvalJobRequest) -> EvalJobSubmitted:
        if req.task_id not in TASKS:
            raise LookupError(f"task '{req.task_id}' không tồn tại")
        p = self._protocol(req.task_id)
        errors = [i for i in validate(p) if i.level == "error"]
        if errors:
            raise StudioInvalidError("protocol có lỗi: " + "; ".join(f"{i.factor}: {i.reason}" for i in errors))
        model = self._model(req.model_id)
        if model is None:
            raise LookupError(f"model '{req.model_id}' không tồn tại")
        self._check_model_fits_task(model, req.task_id)
        if req.level == "confirm" and not req.confirm_suites:
            raise StudioInvalidError("mức xác nhận cần chọn ít nhất một suite (ngoài suite chuẩn)")
        train_py = self.paths.train_python
        if not (train_py and train_py.is_file()):
            raise StudioInvalidError("máy này chưa có môi trường train (STUDIO_TRAIN_PYTHON) để chạy policy server")
        if not (self.isaac_python and self.isaac_python.is_file()):
            raise StudioInvalidError("máy này chưa cấu hình Python của Isaac Sim (STUDIO_ISAAC_PYTHON)")
        scripts = self.scripts_dir  # mặc định do src/main.py đặt (thư mục scripts của backend cũ)
        sim = scripts / p.sim.script if scripts else DEMO_SIM_DIR / p.sim.script
        if not sim.is_file():
            sim = DEMO_SIM_DIR / p.sim.script
        if not (scripts and sim.is_file() and (scripts / "policy_server.py").is_file()):
            raise StudioInvalidError(f"không thấy {p.sim.script} / policy_server.py (STUDIO_SIM_SCRIPTS_DIR)")
        est = self.estimate(req.task_id, req.model_id, req.confirm_suites).levels[req.level]
        if not est.within_budget:
            raise StudioInvalidError(f"ước lượng {est.hours} GPU-giờ vượt ngân sách {self.budget_hours:g} giờ: giảm số "
                                     "suite (mức xác nhận) rồi gửi lại")
        self._check_gate1(req.model_id)
        self._no_duplicate(req)
        root = self.paths.require_root()
        rid = SAFE_ID.sub("_", f"{req.task_id}_{req.model_id}_{time.strftime('%Y%m%d-%H%M%S')}")
        out = self.paths.results / "evalproto" / rid
        out.mkdir(parents=True, exist_ok=False)
        ckpt = str(root / model.path) if model.path else ""
        env = {k: v for k, v in self.jobs.hf_env().items() if k.startswith(("HF_", "PYTHON", "TOKENIZERS"))}
        env.update(STUDIO_DESIGN_DIR=str(self.paths.design), STUDIO_TRAIN_PYTHON=str(train_py),
                   STUDIO_SIM_SCRIPTS_DIR=str(scripts))
        plan = build_plan(
            p, report_id=rid, model_id=req.model_id, checkpoint=ckpt, policy_type=model.model_type,
            uses_language=self._uses_language(model), level=req.level, confirm_suites=req.confirm_suites,
            server_cmd=[str(train_py), "-u", str(scripts / "policy_server.py"), "--checkpoint", ckpt],
            sim_cmd=[str(self.isaac_python), str(sim)], estimate_hours=est.hours, env=env,
            server_cwd=str(scripts.parent), sim_cwd=str(scripts), test_seed=self.test_seed)
        plan_path = out / "plan.json"
        plan_path.write_text(json.dumps(plan, indent=1, ensure_ascii=False), encoding="utf-8")
        cmd = [sys.executable, str(RUNNER), "--plan", str(plan_path)]
        params = {"report": str((out / "report.json").relative_to(root)).replace("\\", "/"), "report_id": rid,
                  "model_id": req.model_id, "task_id": req.task_id, "level": req.level,
                  "suites": len(plan["suites"]), "estimate_hours": est.hours}
        jid = self.jobs.submit("eval", rid, cmd, params, gpu=True)
        return EvalJobSubmitted(id=jid, report_id=rid)

    def _check_gate1(self, model_id: str) -> None:
        """Constitution II / ADR-010: model không qua cổng 1 (`passed = false`, tức có kiểm tra `fail`) thì không chạy
        bước sau. `warn` / `skip` không chặn. Spec 004, X12."""
        if self.gate1 is None:
            return
        result = self.gate1.check(model_id)
        if result is not None and not result.passed:
            failed = [c for c in result.checks if c.status == "fail"]
            raise StudioInvalidError(
                "model không qua kiểm tra tĩnh nên không chạy đánh giá: "
                + "; ".join(f"{c.name}: {c.reason}" for c in failed)
                + ". Sửa theo bước nên làm ở màn Review rồi gửi lại"
            )

    def _no_duplicate(self, req: EvalJobRequest) -> None:
        with self.paths.session() as con:
            dup = one(con, "SELECT id FROM job WHERE type='eval' AND status IN ('queued','running') AND "
                           "json_extract(params,'$.model_id')=? AND json_extract(params,'$.task_id')=?",
                      (req.model_id, req.task_id))
        if dup:
            raise StudioConflictError(f"đã có job đánh giá {req.model_id} trên {req.task_id} đang chờ / chạy (#{dup['id']})")

    # -------------------------------------------------------------- báo cáo
    def _reports_dir(self) -> Path:
        return self.paths.results / "evalproto"

    def _job_status(self, report_id: str) -> str | None:
        """Trạng thái job eval mới nhất của report (`params.report_id`); None nếu không có job (vd báo cáo minh họa)."""
        try:
            with self.paths.session() as con:
                row = one(con, "SELECT status FROM job WHERE type='eval' AND json_extract(params,'$.report_id')=? "
                               "ORDER BY id DESC LIMIT 1", (report_id,))
        except StudioUnavailableError:  # chưa cấu hình / chưa có DB: không tra được, giữ hành vi cũ
            return None
        return row["status"] if row else None

    def _report(self, d: Path) -> dict | None:
        try:
            plan = json.loads((d / "plan.json").read_text(encoding="utf-8"))
            # Spec 004 Q08: hủy job trên Windows kết thúc cưỡng bức runner, `plan.running` có thể kẹt `true`. Job đã ở
            # trạng thái kết thúc thì report không còn chạy, không phụ thuộc cleanup của tiến trình bị giết.
            status = self._job_status(str(plan.get("report_id", d.name)))
            running = False if status in FINISHED_JOB else None
            return summarize(d, Protocol.model_validate(plan["protocol"]), running=running)
        except (OSError, ValueError, KeyError):
            return None

    def list_reports(self, model_id: str | None = None, task_id: str | None = None) -> list[EvalReportSummary]:
        base = self._reports_dir()
        with self.paths.session() as con:  # model đã ẩn (xoá trên web): báo cáo của nó cũng không liệt kê
            hidden = {r[0] for r in con.execute("SELECT id FROM model WHERE hidden=1").fetchall()}
        out = []
        for d in sorted(base.iterdir(), reverse=True) if base.is_dir() else []:
            rep = self._report(d) if (d / "plan.json").is_file() else None
            if rep and rep.get("model_id") in hidden:
                continue
            if rep and (not model_id or rep["model_id"] == model_id) and (not task_id or rep["task_id"] == task_id):
                out.append(EvalReportSummary.model_validate(rep))
        return out

    def _dir(self, report_id: str) -> Path | None:
        if SAFE_ID.search(report_id):
            return None
        d = self._reports_dir() / report_id
        return d if (d / "plan.json").is_file() else None

    def get_report(self, report_id: str) -> EvalReport | None:
        d = self._dir(report_id)
        rep = self._report(d) if d else None
        return None if rep is None else EvalReport.model_validate(rep)

    def report_markdown(self, report_id: str) -> str | None:
        d = self._dir(report_id)
        rep = self._report(d) if d else None
        return None if rep is None else to_markdown(rep)

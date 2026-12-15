"""CI 3 stage đầu của Pipeline đánh giá: Static Check → Noise Check (Dev) → Jetson Check.

Một chỗ dùng chung cho `POST /api/pipeline/ci` (nút "Chạy đánh giá") và tool `start_checkpoint_check` của agent, để AI
chạy đúng chuỗi người dùng chạy từ form (trước đây tool bỏ qua Static Check và không có dừng sớm E01).
"""

from __future__ import annotations

from typing import Any

from src.models.check_flow import pipeline_test_flow
from src.models.checks import CheckRequest, CheckService
from src.models.flow import CiPipelineRequest, CiPipelineResponse, CiStageResult, FlowService, ShelfEvalRequest
from src.models.review import Gate1Checker
from src.models.shelf_local import ShelfLocalScreeningRequest
from src.models.training import DatasetRepository, StudioReader
from src.services.studio_registry import TASK_CAPABILITIES


class CiPipelineService:
    """`local` (đánh giá của tác vụ lấy hàng và bàn giao) gắn sau khi `ShelfLocalJobs` dựng xong ở `main.py`."""

    def __init__(self, checker: Gate1Checker, flow: FlowService, reader: StudioReader, ds_repo: DatasetRepository,
                 checks: CheckService | None, local: Any = None) -> None:
        self.checker, self.flow, self.reader, self.ds_repo, self.checks, self.local = (
            checker, flow, reader, ds_repo, checks, local)
        # Tác vụ đã chọn lúc nhập checkpoint từ Hugging Face (gắn sau ở `main.py`), như `ReviewEvidenceService`
        self.hf_task_of: Any = None

    def task_of(self, model_id: str) -> str | None:
        """Tác vụ của checkpoint (qua dataset); None nếu không có model."""
        detail = self.reader.get_model(model_id)
        if detail is None:
            return None
        ds_id = detail.model.dataset_id
        ds = self.ds_repo.get_dataset(ds_id) if ds_id else None
        hf_task = self.hf_task_of(model_id) if self.hf_task_of else None
        return (ds.task_id if ds and ds.task_id else None) or hf_task or (
            "dual_orca_pick" if detail.model.robot_id == "yellowarm_orca_dual" else "shelfpicking_local_data"
        )

    def run(self, req: CiPipelineRequest) -> CiPipelineResponse:
        """Noise Check theo tác vụ: bộ thử cũ (shelf picking), screening trên kịch bản có telemetry lỗi (lấy hàng và
        bàn giao), test sim (ORCA). Jetson (chỉ ORCA) chạy SAU khi test sim đạt, qua lần kiểm của màn Kiểm tra.
        Model không tồn tại → `LookupError`."""
        detail = self.reader.get_model(req.model_id)
        if detail is None:
            raise LookupError(f"model '{req.model_id}' không tồn tại")

        gate1 = self.checker.check(req.model_id)
        if gate1 is None or not gate1.passed:
            failed = [f"{c.label}: {c.reason}" for c in (gate1.checks if gate1 else []) if c.status == "fail"]
            stop = "Dừng vì Static Check không đạt"
            return CiPipelineResponse(
                model_id=req.model_id,
                static_check=CiStageResult(status="failed", detail="; ".join(failed) or "Không đọc được checkpoint"),
                noise_check=CiStageResult(status="skipped", detail=stop),
                jetson_check=CiStageResult(status="skipped", detail=stop),
            )
        passed_cnt = sum(1 for c in gate1.checks if c.status == "pass")
        static_res = CiStageResult(status="passed", detail=f"{passed_cnt}/{len(gate1.checks)} kiểm tra tĩnh đạt")

        def out(noise: CiStageResult, jetson: CiStageResult) -> CiPipelineResponse:
            return CiPipelineResponse(model_id=req.model_id, static_check=static_res, noise_check=noise,
                                      jetson_check=jetson)

        task_id = self.task_of(req.model_id) or ""
        kind = TASK_CAPABILITIES.get(task_id, {}).get("eval_kind")
        if kind == "flow_check":
            return out(*ci_orca(req.model_id, task_id, (detail.model.model_type or "").lower(), self.flow, self.checks))

        no_jetson = CiStageResult(status="skipped", detail="Jetson hiện chỉ hỗ trợ kiểm tra trực tiếp cho tác vụ ORCA")
        if kind == "local_fc":  # Franka: Jetson Check chạy sau khi Noise Check (Dev) có kết quả và không "Không đạt"
            no_jetson = CiStageResult(status="skipped", detail="Chạy sau Noise Check (Dev): nút Chạy Jetson Check ở stage 3")
        if kind not in ("local_fc", "noise_set"):  # tác vụ người dùng khai, chưa có sim: không có gì để chạy Noise Check
            return out(CiStageResult(status="skipped", detail=f"Tác vụ {task_id or '(chưa rõ)'} chưa có Noise Check trong sim"),
                       no_jetson)
        try:
            if kind == "local_fc":
                if self.local is None:
                    raise RuntimeError("máy này chưa nối đánh giá của tác vụ lấy hàng và bàn giao")
                dev = [b.version for b in self.local.list_benchmarks() if b.split == "dev" and not b.illustrative]
                version = req.benchmark if req.benchmark in dev else self.local.latest_version("dev")
                if version is None:
                    raise RuntimeError("chưa có kịch bản dev của tác vụ; tạo ở Chuẩn bị → Kịch bản")
                noise_job = self.local.submit_screening(
                    ShelfLocalScreeningRequest(version=version, model_id=req.model_id, early_stop_e01=req.early_stop_e01)
                )
            else:
                noise_job = self.flow.submit_shelf_eval(
                    ShelfEvalRequest(benchmark=req.benchmark, model_id=req.model_id, early_stop_e01=req.early_stop_e01)
                )
        except Exception as exc:
            return out(CiStageResult(status="failed", detail=str(exc)),
                       CiStageResult(status="skipped", detail="Bỏ qua vì Noise Check không xếp được job"))
        return out(CiStageResult(status="queued", job_id=noise_job.id, detail=f"Job #{noise_job.id} ({noise_job.name})"),
                   no_jetson)


def ci_orca(model_id: str, task_id: str, family: str, flow: FlowService,
            checks: CheckService | None) -> tuple[CiStageResult, CiStageResult]:
    """ORCA: một lần kiểm của màn Kiểm tra (test sim 20 seed → Jetson 20 lượt khi sim đạt). Jetson do lần kiểm gửi khi sim
    đã đạt (`CheckJobs.on_job_event`), không xếp trước."""
    if checks is None:
        return (CiStageResult(status="failed", detail="máy này chưa nối dịch vụ kiểm tra (test sim)"),
                CiStageResult(status="skipped", detail="Bỏ qua vì Noise Check không chạy"))
    jetson_why = None
    if family not in ("act", "smolvla"):
        jetson_why = "Jetson chỉ hỗ trợ ACT và SmolVLA"
    else:
        try:
            if not flow.device_status().jetson_configured:
                jetson_why = "Máy này chưa cấu hình Jetson (STUDIO_JETSON_HOST / STUDIO_JETSON_AGENT_URL)"
        except Exception as exc:  # không đọc được cấu hình thiết bị: coi như không có Jetson
            jetson_why = f"Không đọc được cấu hình Jetson: {exc}"
    try:
        run = checks.create(CheckRequest(model_id=model_id, task_id=task_id, test_flow_id="pipeline"),
                            test_flow=pipeline_test_flow(jetson=jetson_why is None))
    except Exception as exc:
        return (CiStageResult(status="failed", detail=str(exc)),
                CiStageResult(status="skipped", detail="Bỏ qua vì Noise Check không xếp được job"))
    if run.simtest_job_id is not None:
        noise = CiStageResult(status="queued", job_id=run.simtest_job_id,
                              detail=f"Job #{run.simtest_job_id} (test sim 20 seed, lần kiểm {run.id})")
    elif run.build_job_id is not None:
        noise = CiStageResult(status="queued", job_id=run.build_job_id,
                              detail=f"Đang so bản nén (job #{run.build_job_id}), xong thì chạy test sim (lần kiểm {run.id})")
    else:
        why = "; ".join(run.verdict.reasons) or run.verdict.headline
        return (CiStageResult(status="failed", detail=why),
                CiStageResult(status="skipped", detail="Bỏ qua vì Noise Check không chạy"))
    jetson = (CiStageResult(status="skipped", detail=jetson_why) if jetson_why else
              CiStageResult(status="waiting", detail=f"Chạy sau khi Noise Check đạt (lần kiểm {run.id})"))
    return noise, jetson

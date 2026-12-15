"""Tool huấn luyện và kiểm tra checkpoint từ LLM agent (đều nằm trong RISKY_TOOL_NAMES để qua HITL)."""

from __future__ import annotations

import json

from langchain_core.tools import tool

from src.models.checks import CheckService
from src.models.flow import CiPipeline, CiPipelineRequest, FlowService
from src.models.training import JobRunner, TrainJobRequest

_job_runner: JobRunner | None = None
_check_service: CheckService | None = None
_flow_service: FlowService | None = None
_ci_pipeline: CiPipeline | None = None


def set_workflow_services(
    *,
    job_runner: JobRunner | None = None,
    check_service: CheckService | None = None,
    flow_service: FlowService | None = None,
    ci_pipeline: CiPipeline | None = None,
) -> None:
    """Tiêm service từ composition root (`src/main.py`) hoặc test fixture."""
    global _job_runner, _check_service, _flow_service, _ci_pipeline
    if ci_pipeline is not None:
        _ci_pipeline = ci_pipeline
    if job_runner is not None:
        _job_runner = job_runner
    if check_service is not None:
        _check_service = check_service
    if flow_service is not None:
        _flow_service = flow_service


def reset_workflow_services() -> None:
    global _job_runner, _check_service, _flow_service, _ci_pipeline
    _ci_pipeline = None
    _job_runner = None
    _check_service = None
    _flow_service = None


@tool
def train_policy(
    dataset_id: str,
    model_type: str = "act",
    run_name: str = "",
    steps: int = 10000,
    batch_size: int = 8,
    init_model_id: str | None = None,
    validation_dataset_id: str | None = None,
    validation_holdout: float | None = 0.1,
) -> str:
    """[RISKY — cần human approval] Gửi job huấn luyện policy VLA (job GPU).

    Args:
        dataset_id: Mã dataset đã có (vd. `franka_shelf_v1`, `dual_orca_pick_v1_all`).
        model_type: `"act"`, `"smolvla"` hoặc `"turbovla"`.
        run_name: Tên lượt huấn luyện (chữ/số/`_`/`-`, bỏ trống sẽ báo lỗi nếu không hợp lệ).
        steps: Số bước huấn luyện (mặc định 10000).
        batch_size: Kích thước batch (mặc định 8).
        init_model_id: Checkpoint cha nếu huấn luyện tiếp (vd. `act_v1/010000`), hoặc None để train mới.
        validation_dataset_id: Dataset validation đi cùng (tùy chọn).
        validation_holdout: Tỉ lệ tách validation nếu không có bộ riêng (mặc định 0.1).
    """
    if _job_runner is None:
        raise RuntimeError("JobRunner chưa được cấu hình trên máy chủ này")
    req = TrainJobRequest(
        dataset_id=dataset_id,
        model_type=model_type,  # type: ignore[arg-type]
        run_name=run_name,
        steps=steps,
        batch_size=batch_size,
        init_model_id=init_model_id or None,
        validation_dataset_id=validation_dataset_id or None,
        validation_holdout=None if validation_dataset_id else validation_holdout,
    )
    optional = ("init_model_id", "validation_dataset_id", "validation_holdout")
    jid = _job_runner.submit_train(**req.model_dump(exclude={k for k in optional if getattr(req, k) is None}))
    return json.dumps(
        {"job_id": jid, "run_name": req.run_name, "dataset_id": req.dataset_id, "model_type": req.model_type},
        ensure_ascii=False,
    )


@tool
def start_checkpoint_check(model_id: str, benchmark: str = "v1", early_stop_e01: bool = True) -> str:
    """[RISKY — cần human approval] CHỈ dùng để KHỞI CHẠY Pipeline đánh giá cho checkpoint: Static Check → Noise Check
    (Dev) → Jetson Check, đúng chuỗi của nút "Chạy đánh giá" trên web (job GPU). Tác vụ suy ra từ dataset của checkpoint.
    KHÔNG dùng khi người dùng hỏi kết quả đã có, hỏi vì sao checkpoint rớt/yếu, hoặc hỏi tiến độ (hãy dùng
    `get_pipeline_stage_detail` / `list_pipeline_runs`).

    Args:
        model_id: Mã checkpoint (vd. `act_shelf_v1/010000`).
        benchmark: Bộ thử / kịch bản split dev (vd. `"v1"`); tác vụ lấy hàng và bàn giao không có bộ này thì dùng bộ
            mới nhất. Tác vụ ORCA không dùng (test sim 20 seed).
        early_stop_e01: Chạy E01 (cảnh chuẩn) trước, không đạt ngưỡng thì dừng sớm để tiết kiệm GPU (mặc định bật;
            tác vụ ORCA bỏ qua).
    """
    if _ci_pipeline is None:
        raise RuntimeError("CiPipeline chưa được cấu hình trên máy chủ này")
    out = _ci_pipeline.run(CiPipelineRequest(model_id=model_id, benchmark=benchmark or "v1",
                                             early_stop_e01=early_stop_e01))
    return out.model_dump_json()

"""Propose a controlled training follow-up using read-only Studio services."""

import re
from typing import Literal

from pydantic import BaseModel, Field

from src.config import get_settings
from src.local_agent.eval_summary import EvalAnswer, EvalQuestion, _fold, resolve
from src.models.auth import DEMO_MAX_TRAIN_BATCH, DEMO_MAX_TRAIN_STEPS
from src.models.shelf_local import FilterPreviewRequest, ShelfLocalService
from src.models.training import StudioReader


class TrainAdvicePatch(BaseModel):
    copilot_mode: Literal["train"] = "train"
    robot_id: Literal["franka_fr3"] = "franka_fr3"
    model_type: Literal["smolvla", "act", "turbovla"]
    init_model_id: str
    dataset_id: str
    steps: int = Field(gt=0)
    batch_size: int = Field(gt=0)
    filter_enabled: bool
    filter_ranges: dict[str, list[float]] | None = None
    filter_gap: dict[str, float] | None = None
    phase_preset: Literal["sqrt"] = "sqrt"


_OPEN_TRAIN_FORM = (
    r"(?:mo|chuyen (?:sang|den|toi)|di (?:den|toi))\s+(?:(?:form|trang|man)\s+)?(?:train|huan luyen)\b"
)


def _opens_train_form(question: str) -> bool:
    folded = _fold(question)
    return bool(re.search(rf"\b{_OPEN_TRAIN_FORM}", folded)) and not re.search(
        rf"\b(?:dung|khong(?: can| duoc)?|chua can)\s+{_OPEN_TRAIN_FORM}", folded,
    )


def wants_train_advice(text: str) -> bool:
    question = _fold(text)
    if re.search(r"\b(?:chay ngay|chay.*bay gio|train ngay|train.*bay gio|bat dau|tu dong|tao job|gui job|submit)\b", question):
        return False
    ask = re.search(r"\b(?:nen|goi y|de xuat|tu van|the nao|lam sao)\b", question)
    topic = re.search(
        r"\b(?:train|huan luyen|fine[ -]?tune|cau hinh train|(?:sua|cai thien)\s+(?:model|checkpoint|mo hinh))\b",
        question,
    )
    return bool(ask and topic) or _opens_train_form(text)


def answer_train_advice(
    question: EvalQuestion,
    catalog: list[str],
    latest_dev: str | None,
    service: ShelfLocalService,
    reader: StudioReader,
) -> EvalAnswer:
    answer = resolve(question, catalog, latest_dev)
    target = answer.target
    if target is None:
        return answer

    eval_result = service.results(target.version, target.split, target.model_id, question.context.threshold)
    answer.tool_calls.append("shelf_local.results")
    rows = [s for s in eval_result.suites if s.n and (target.suite is None or s.suite == target.suite)]
    scope = f"{target.model_id} · {target.version}/dev"
    weak = next((s for s in rows if s.state == "weak" and s.top_fc == "FC02"), None)
    if not rows:
        answer.response = f"{scope} chưa có kết quả screening cho phạm vi này. Chạy Noise Check trước khi chọn hướng train lại."
        return answer
    if weak is None:
        answer.response = (
            f"Chưa có bằng chứng từ {scope} cho thấy hụt gắp là điểm yếu chính ở suite không đạt. "
            "Mình chưa đề xuất tăng mẫu khâu kẹp; hãy xem thêm nhóm lỗi hoặc chạy thêm trial nếu kết quả chưa đủ."
        )
        return answer

    model = reader.get_model(target.model_id)
    answer.tool_calls.append("studio_reader.get_model")
    if not model or not model.model.dataset_id or model.model.model_type not in {"smolvla", "act", "turbovla"}:
        answer.response = "Chưa xác nhận được cấu hình checkpoint hoặc dataset gốc để điền form."
        return answer
    m = model.model
    dataset = reader.get_dataset(m.dataset_id)
    answer.tool_calls.append("studio_reader.get_dataset")
    if (
        not dataset or not dataset.path or dataset.split == "validation" or not dataset.episodes
        or dataset.status not in {None, "ok"} or dataset.task_id != "shelfpicking_local_data"
        or dataset.robot_id != m.robot_id or m.robot_id != "franka_fr3"
        or not dataset.data_check or dataset.data_check.status != "pass"
        or not m.state_dim or not m.action_dim
        or (dataset.state_dim, dataset.action_dim) != (m.state_dim, m.action_dim)
        or not set(m.cameras).issubset(dataset.cameras or [])
    ):
        answer.response = "Dataset gốc thiếu thông tin, không còn khả dụng hoặc không khớp với checkpoint. Chưa điền form Train."
        return answer

    ranges = eval_result.key.get("train_ranges") or None
    preview = service.filter_preview(FilterPreviewRequest(
        dataset_id=dataset.id, ranges=ranges, version=target.version, validation_holdout=0.1,
    ))
    answer.tool_calls.append("shelf_local.filter_preview")
    phases = preview.phases or {}
    squeeze = next((
        row.get("frame_share") for row in phases.get("profile", []) if row["phase"] == "squeeze"
    ), None)
    if not preview.ok or phases.get("error") or not isinstance(squeeze, (int, float)) or not 0 < squeeze < 1:
        answer.response = (
            f"{weak.suite} đạt {weak.k}/{weak.n} và thường gặp hụt gắp, "
            "nhưng preview dataset chưa xác nhận được bộ lọc hoặc phân khâu để tăng mẫu. Chưa điền form Train."
        )
        return answer

    settings = get_settings()
    steps = min(4000, settings.studio_train_max_steps)
    batch = min(model.run.batch_size or 8 if model.run else 8, settings.studio_train_max_batch)
    if settings.demo_mode:
        steps, batch = min(steps, DEMO_MAX_TRAIN_STEPS), min(batch, DEMO_MAX_TRAIN_BATCH)
    patch = TrainAdvicePatch(
        model_type=m.model_type, init_model_id=m.id, dataset_id=dataset.id, steps=steps, batch_size=batch,
        filter_enabled=bool(ranges), filter_ranges=preview.ranges if ranges else None,
        filter_gap=preview.gap if ranges else None,
    )
    answer.form_patch = patch.model_dump(exclude_none=True)
    if _opens_train_form(question.message):
        answer.form_patch["suggest_href"] = "/train"
    filter_note = "giữ khoảng lọc DR" if ranges else "dùng dataset không lọc DR"
    failure_count = weak.fc.get("FC02")
    fc_note = f" ({failure_count.count} lượt)" if failure_count and failure_count.measured_n else ""
    answer.response = (
        f"{scope}: {weak.suite} đạt {weak.k}/{weak.n}, lỗi chính là hụt gắp{fc_note}. "
        f"Đề xuất train tiếp {steps} bước, batch {batch}, dùng {dataset.id}, {filter_note} và chọn "
        "Lấy mẫu theo khâu → Nhẹ để tăng vừa phải mẫu khâu kẹp. "
        f"Đây là thử nghiệm dựa trên {weak.suite}; kết quả hiện tại chưa xác định nguyên nhân hụt gắp. "
        "Bạn có thể xem lại đề xuất trên form Train trước khi chạy."
    )
    return answer

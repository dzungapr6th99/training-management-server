"""Explain registered task evaluation definitions without resolving checkpoint results."""

import re
from pathlib import Path

from src.config import get_settings
from src.local_agent.eval_summary import FC_LABELS, EvalAnswer, _fold, _suite
from src.local_agent.training_design.catalog import ALIASES
from src.services import shelf_local
from src.services.eval_protocol import list_protocols
from src.services.shelf_local_jobs import SUPPORTED

SHELF_CHECKS = {
    "E01": "cảnh chuẩn",
    "E02": "độ lệch vị trí vật; chưa thay đổi đầy đủ hướng vật",
    "E04": "che khuất bởi món phía sau, chưa bao phủ mọi dạng che khuất",
    "E07": "ánh sáng; chưa thay đổi đầy đủ bề ngoài vật",
    "E08": "khối lượng và ma sát, hiện thay đổi cùng trục",
    "E09": "làm theo câu lệnh; phụ thuộc model có nhận ngôn ngữ",
    "C1": "kết hợp lệch vị trí và vật phía sau",
    "C2": "kết hợp ánh sáng và che khuất",
}


def _task_matches(text, tasks):
    exact = [t for t in tasks if re.search(rf"(?<![\w-]){re.escape(t.id)}(?![\w-])", text, re.I)]
    if exact:
        return exact
    folded = _fold(text)
    return [t for t in tasks if any(name and re.search(rf"(?<!\w){re.escape(_fold(name))}(?!\w)", folded)
                                   for name in [t.name or "", *ALIASES.get(t.id, [])])]


def answer_task_guide(request, reader, *, page_model_id=None):
    tasks = reader.list_tasks()
    tools = ["studio_reader.list_tasks"]
    matches = _task_matches(request.raw_input or request.message, tasks)
    if not matches and page_model_id:
        detail = reader.get_model(page_model_id)
        tools.append("studio_reader.get_model")
        dataset = reader.get_dataset(detail.model.dataset_id) if detail and detail.model.dataset_id else None
        if dataset:
            tools.append("studio_reader.get_dataset")
            matches = [t for t in tasks if t.id == dataset.task_id]
    if len(matches) != 1:
        options = matches or tasks
        return EvalAnswer(action="clarify", used_local_model=True, tool_calls=tools,
                          response="Bạn muốn hỏi định nghĩa đánh giá của task nào? Các task phù hợp: "
                          + ", ".join(t.id for t in options) + ". Không cần chọn checkpoint cho câu hỏi này.")
    task = matches[0]
    lines = [f"Task {task.id}: {task.description or task.name or task.id}"]
    if task.id == shelf_local.TASK:
        tools.append("task_guide.shelf_protocol")
        requested = list(dict.fromkeys(_suite(code) for code in re.findall(r"\b(?:E0?[1-9]|C[1-3]|F0?[1-4]|B0?[12]|P0?[12])\b", request.raw_input or request.message, re.I)))
        lines.append("Eval theo dõi: đóng kẹp trong ô kệ → giữ đúng vật → rút đúng vật khỏi kệ → đưa đúng vật vào thùng.")
        suites = [code for code in SUPPORTED if not requested or code in requested]
        lines.append("Các nhóm cảnh sim hiện chạy được" + (" trong phạm vi bạn hỏi" if requested else "") + ":")
        lines.extend(f"- {code}: {SHELF_CHECKS.get(code, 'nhóm cảnh đã được sim khai báo')}." for code in suites)
        unsupported = [code for code in shelf_local.SUITE_ORDER
                       if code not in {*SUPPORTED, *shelf_local.FAULT_SUITES, *shelf_local.BASELINE_SUITES,
                                       *shelf_local.POSE_SUITES}]
        if not requested or any(code in unsupported for code in requested):
            lines.append("Sim chưa hỗ trợ: " + ", ".join(code for code in unsupported if not requested or code in requested)
                         + " (kệ chật/geometry/kích thước vật); không tính chúng là model thất bại.")
        if not requested or any(code in shelf_local.FAULT_SUITES for code in requested):
            lines.append("Có nhóm fault injection trên cảnh chuẩn: F01 trễ điều khiển, F02 mờ/nhiễu camera, F03 nhiễu khớp/action, F04 câu lệnh rỗng. Các nhóm này chạy qua proxy khi eval checkpoint.")
        if not requested or any(code in shelf_local.BASELINE_SUITES for code in requested):
            lines.append("Có đối chứng B01 classic_bt và B02 hybrid_bt trên cảnh chuẩn; không phải kết quả của model đang hỏi.")
        if not requested or any(code in shelf_local.POSE_SUITES for code in requested):
            lines.append("Có bài test tư thế vật trên cảnh chuẩn (dữ liệu train không có tư thế này): P01 tư thế vật đích (dev: "
                         "nghiêng 10–30° có điểm tựa, xoay trong giới hạn kẹp; Final Test: nằm, lộn ngược, đổ, xoay quá cỡ "
                         "kẹp), P02 lộn xộn chỉ ở Final Test. Chỉ là cảnh báo, không tính vào Đạt / Không đạt.")
        lines.append("Báo cáo gồm tỉ lệ thành công, khoảng tin cậy Wilson 95%, các mốc thao tác và FC01–FC08: "
                     + "; ".join(f"{key} {label}" for key, label in FC_LABELS.items()) + ".")
        lines.append("Các mã FC được diễn giải theo phiên bản luật chấm; va kệ FC04 có thể được báo như cảnh báo, không mặc định mọi mã FC đều làm trial thất bại.")
        lines.append("Dev dùng screening/chạy thêm để cải thiện; test là bộ tách biệt cho Final Test. ID/OOD được xét theo phạm vi huấn luyện của checkpoint. Đây là định nghĩa kiểm tra, chưa phải điểm của một model cụ thể.")
    else:
        settings = get_settings()
        directory = getattr(settings, "studio_eval_protocols_dir", None)
        protocols = [p for p in list_protocols(Path(directory) if directory else None) if p.task_id == task.id]
        tools.append("eval_protocol.list_protocols")
        if not protocols:
            lines.append("Chưa có protocol eval chi tiết đã đăng ký cho task này; hiện chỉ xác nhận được mô tả task phía trên.")
        for protocol in protocols:
            lines.append(f"Protocol {protocol.ref}, sim {protocol.sim.kind}; các yếu tố kiểm tra: "
                         + ", ".join(f.name + " (" + f.where + ")" for f in protocol.factors) + ".")
            lines.append("Các yếu tố sim khai báo hỗ trợ: " + ", ".join(protocol.sim.supports) + ".")
    return EvalAnswer(action="read", response="\n".join(lines), used_local_model=True, tool_calls=tools,
                      scenario="task_guide:" + task.id)

"""Tool registry — MỘT chỗ duy nhất liệt kê tool agent được dùng.

Vì sao tồn tại: reason node cần biết tool hợp lệ để validate quyết định
của LLM (LLM bịa tên tool → fail loudly thay vì KeyError ở xa chỗ lỗi).
Tool rủi ro đánh dấu qua RISKY_TOOL_NAMES để graph route HITL.
"""

from src.agents.tools.dataset_tools import (
    generate_orca_dataset,
    generate_shelf_dataset,
    get_dataset_detail,
    inspect_dataset_coverage,
    search_datasets,
    search_robots,
    search_tasks,
)
from src.agents.tools.knowledge import calculate, search_knowledge
from src.agents.tools.mcp_tool import mcp_knowledge_lookup
from src.agents.tools.pipeline_tools import (
    get_checkpoint_history,
    get_job_detail,
    get_model_training_info,
    get_pipeline_stage_detail,
    list_jobs,
    list_models,
    list_pipeline_runs,
)
from src.agents.tools.risky_tools import RISKY_TOOL_NAMES, send_email
from src.agents.tools.shelf_local_tools import (
    precheck_rerun_shelf_local_eval,
    precheck_train_shelf_local,
    rerun_shelf_local_eval,
    shelf_local_eval_summary,
    train_shelf_local,
)
from src.agents.tools.workflow_tools import start_checkpoint_check, train_policy

TOOL_REGISTRY: dict = {
    "search_knowledge": search_knowledge,
    "calculate": calculate,
    "mcp_knowledge_lookup": mcp_knowledge_lookup,
    "send_email": send_email,
    "generate_shelf_dataset": generate_shelf_dataset,
    "generate_orca_dataset": generate_orca_dataset,
    "search_datasets": search_datasets,
    "get_dataset_detail": get_dataset_detail,
    "inspect_dataset_coverage": inspect_dataset_coverage,
    "search_robots": search_robots,
    "search_tasks": search_tasks,
    "train_policy": train_policy,
    "start_checkpoint_check": start_checkpoint_check,
    "list_pipeline_runs": list_pipeline_runs,
    "get_pipeline_stage_detail": get_pipeline_stage_detail,
    "get_job_detail": get_job_detail,
    "list_jobs": list_jobs,
    "list_models": list_models,
    "get_model_training_info": get_model_training_info,
    "get_checkpoint_history": get_checkpoint_history,
    "shelf_local_eval_summary": shelf_local_eval_summary,
    "rerun_shelf_local_eval": rerun_shelf_local_eval,
    "train_shelf_local": train_shelf_local,
}

# Tool có kết quả là nguyên liệu cho đề xuất trên form (khoảng lọc DR, checkpoint cha, dataset): sau khi chạy, graph luôn
# quay lại bước suy luận để ghi `form_patch` từ dữ liệu thật, kể cả khi bước gọi tool đã đặt `enough_data`.
FORM_SOURCE_TOOLS: frozenset[str] = frozenset({"shelf_local_eval_summary"})

# Kiểm tham số của tool chạy job TRƯỚC khi dừng chờ phê duyệt (chỉ đọc): tham số sai (vd. dataset tự đặt tên) thì không
# đưa thẻ phê duyệt một job không chạy được cho người dùng, mà ghi TOOL_ERROR để agent hỏi lại.
RISKY_PRECHECKS: dict = {"train_shelf_local": precheck_train_shelf_local,
                         "rerun_shelf_local_eval": precheck_rerun_shelf_local_eval}

__all__ = [
    "TOOL_REGISTRY",
    "RISKY_TOOL_NAMES",
    "FORM_SOURCE_TOOLS",
    "RISKY_PRECHECKS",
    "search_knowledge",
    "calculate",
    "mcp_knowledge_lookup",
    "send_email",
    "generate_shelf_dataset",
    "generate_orca_dataset",
    "search_datasets",
    "get_dataset_detail",
    "get_job_detail",
    "list_jobs",
    "list_models",
    "inspect_dataset_coverage",
    "search_robots",
    "search_tasks",
    "train_policy",
    "start_checkpoint_check",
    "list_pipeline_runs",
    "get_pipeline_stage_detail",
    "get_model_training_info",
    "get_checkpoint_history",
    "shelf_local_eval_summary",
    "rerun_shelf_local_eval",
    "train_shelf_local",
]

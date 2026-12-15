"""Tool sinh dataset từ LLM agent (chạy job GPU → nằm trong RISKY_TOOL_NAMES để qua HITL)."""

from __future__ import annotations

import json

from langchain_core.tools import tool

from src.agents.tools.hints import SEE_ALSO
from src.models.flow import FlowService, GenerateJobRequest, ShelfGenerateJobRequest
from src.models.training import DatasetRepository

_flow_service: FlowService | None = None
_dataset_repo: DatasetRepository | None = None


def set_flow_service(svc: FlowService | None, dataset_repo: DatasetRepository | None = None) -> None:
    """Tiêm `FlowService` và `DatasetRepository` từ composition root (`src/main.py`) hoặc test fixture."""
    global _flow_service, _dataset_repo
    _flow_service = svc
    if dataset_repo is not None:
        _dataset_repo = dataset_repo


def _require_flow() -> FlowService:
    if _flow_service is None:
        raise RuntimeError("FlowService chưa được cấu hình trên máy chủ này")
    return _flow_service


@tool
def generate_shelf_dataset(
    name: str,
    demos: int = 300,
    seed_range: str = "train",
    visual_lo: float = 25.0,
    visual_hi: float = 75.0,
    spatial_lo: float = 25.0,
    spatial_hi: float = 75.0,
    physical_lo: float = 25.0,
    physical_hi: float = 75.0,
    geometry_lo: float = 25.0,
    geometry_hi: float = 75.0,
    preset: str | None = None,
) -> str:
    """[RISKY — cần human approval] Sinh dataset shelf picking cho Franka FR3 trong Isaac Sim (job GPU).

    Args:
        name: Tên bộ dataset (tạo thành `franka_shelf_<name>`).
        demos: Số demo thành công cần ghi (10–1000).
        seed_range: "train" (0–39 999) hoặc "validation" (50 000+).
        visual_lo: Biên dưới nhóm ánh sáng/màu (10–90).
        visual_hi: Biên trên nhóm ánh sáng/màu (10–90).
        spatial_lo: Biên dưới nhóm vị trí/che khuất (10–90).
        spatial_hi: Biên trên nhóm vị trí/che khuất (10–90).
        physical_lo: Biên dưới nhóm vật lý (10–90).
        physical_hi: Biên trên nhóm vật lý (10–90).
        geometry_lo: Biên dưới nhóm kích thước (10–90).
        geometry_hi: Biên trên nhóm kích thước (10–90).
        preset: Tên preset tùy chọn (narrow, standard, wide, custom).
    """
    svc = _require_flow()
    req = ShelfGenerateJobRequest(
        name=name,
        demos=demos,
        seed_range=seed_range,  # type: ignore[arg-type]
        ranges={
            "visual": (visual_lo, visual_hi),
            "spatial": (spatial_lo, spatial_hi),
            "physical": (physical_lo, physical_hi),
            "geometry": (geometry_lo, geometry_hi),
        },
        preset=preset,
    )
    out = svc.submit_generate_shelf(req)
    return json.dumps({"job_id": out.id, "name": out.name, "result": out.result}, ensure_ascii=False)


@tool
def generate_orca_dataset(
    task_id: str,
    set_name: str,
    clean: int = 70,
    dart: int = 30,
    seed_range: str = "train",
    randomize: bool = False,
) -> str:
    """[RISKY — cần human approval] Sinh dataset cho robot hai tay YellowArm + ORCA trong Isaac Sim (job GPU).

    Args:
        task_id: "dual_orca_pick" hoặc "dual_orca_shop".
        set_name: Tên bộ (tạo thành `<task_id>_<set_name>_all`).
        clean: Số episode sạch mỗi worker (2 worker).
        dart: Số episode nhiễu DART mỗi worker.
        seed_range: "train" (0–39 999) hoặc "validation" (50 000+).
        randomize: Domain randomization (chỉ dùng cho dual_orca_shop).
    """
    svc = _require_flow()
    req = GenerateJobRequest(
        task_id=task_id,  # type: ignore[arg-type]
        set_name=set_name,
        clean=clean,
        dart=dart,
        seed_range=seed_range,  # type: ignore[arg-type]
        randomize=randomize,
    )
    out = svc.submit_generate(req)
    return json.dumps({"job_id": out.id, "name": out.name, "result": out.result}, ensure_ascii=False)


def _matches(keyword: str, haystack: str) -> bool:
    """Mọi từ của từ khoá đều có trong chuỗi (không cần liền nhau): "gắp đặt vào hộp" khớp "Gắp vật đặt vào hộp"."""
    return all(word in haystack for word in keyword.split())


@tool
def search_datasets(
    keyword: str = "",
    robot_id: str = "",
    task_id: str = "",
    split: str = "",
) -> str:
    """[Read-only] Tìm danh sách dataset thật hiện có trong hệ thống theo từ khóa, robot_id, task_id hoặc split.
    `blocked=true` nghĩa là dataset KHÔNG QUA kiểm dữ liệu (lý do ở `data_check.label` / `data_check.reason`), nên chưa
    train được cho tới khi sửa; nói theo lý do đó, không gọi là "bị khóa". Chỉ đặt bộ lọc user nêu: dataset chưa gán split
    (split null) không khớp bộ lọc split, nên hỏi "dataset nào bị chặn" thì để trống mọi bộ lọc.

    Args:
        keyword: Từ khóa tìm trong id, task_id, robot_id hoặc ghi chú (tùy chọn).
        robot_id: Lọc theo mã robot, vd. "franka_fr3" hoặc "yellowarm_orca_dual" (tùy chọn).
        task_id: Lọc theo mã tác vụ, vd. "franka_shelf_pick", "dual_orca_pick", "dual_orca_shop" (tùy chọn).
        split: Lọc theo split: "train" hoặc "validation" (tùy chọn).
    """
    if _dataset_repo is None:
        return json.dumps({"error": "DatasetRepository chưa được cấu hình", "datasets": []}, ensure_ascii=False)
    items = _dataset_repo.list_datasets(
        robot=robot_id.strip() or None,
        task=task_id.strip() or None,
        include_old=False,
    )
    kw = keyword.strip().lower()
    sp = split.strip().lower()
    # Tên tác vụ (tiếng Việt) cũng là từ khoá hợp lệ: user hỏi "dataset của tác vụ gắp đặt vào hộp" (benchmark 05/12, page-20).
    task_names = ({t.id: t.name or "" for t in _dataset_repo.list_tasks()}  # type: ignore[attr-defined]
                  if kw and hasattr(_dataset_repo, "list_tasks") else {})
    matched = []
    for d in items:
        if sp and (d.split or "").lower() != sp:
            continue
        hay = f"{d.id} {d.task_id or ''} {task_names.get(d.task_id or '', '')} {d.robot_id or ''} {d.note or ''}".lower()
        if kw and not _matches(kw, hay):
            continue
        row: dict = {
            "id": d.id,
            "robot_id": d.robot_id,
            "task_id": d.task_id,
            "episodes": d.episodes,
            "split": d.split,
            "status": d.status,
            # Kiểm dữ liệu không đạt thì cổng 1 và POST /api/jobs/train từ chối dataset này (DataCheck, FR-007b).
            "blocked": d.data_check is not None and d.data_check.status == "fail",
        }
        if row["blocked"] and d.data_check is not None:
            # lý do và cách sửa lấy nguyên từ kiểm dữ liệu: agent không tự suy ra lỗi từ tên robot / ghi chú
            row["data_check"] = d.data_check.model_dump()
        matched.append(row)
    out: dict = {"total": len(matched), "datasets": matched[:15]}
    if kw and not matched and items:
        # Từ khoá là tên tác vụ tiếng Việt ("gắp đặt vào hộp") không khớp mã nào: benchmark 05/12 agent trả lời "không có
        # dataset" dù tác vụ có 2 dataset. Chỉ cách tra theo mã tác vụ.
        out[SEE_ALSO] = (f"Không có dataset khớp từ khoá '{keyword.strip()}' trong mã / ghi chú; đây KHÔNG phải kết luận là "
                         "tác vụ chưa có dataset. Tên tác vụ: tra search_tasks lấy task_id rồi gọi "
                         "search_datasets(task_id=...), hoặc gọi search_datasets() không từ khoá để xem cả danh sách.")
    return json.dumps(out, ensure_ascii=False)


@tool
def get_dataset_detail(dataset_id: str) -> str:
    """[Read-only] Đọc chi tiết MỘT dataset: robot, tác vụ, số episode / frame, camera, kết quả kiểm dữ liệu (`data_check`:
    label, reason, next_step), có thống kê chuẩn hóa hay không và các run đã train trên nó. Dùng khi user hỏi về dataset đang
    xem hoặc vì sao dataset bị chặn.

    Args:
        dataset_id: Mã dataset, vd. "sim-gen-v3".
    """
    if _dataset_repo is None:
        return json.dumps({"error": "DatasetRepository chưa được cấu hình"}, ensure_ascii=False)
    d = _dataset_repo.get_dataset(dataset_id.strip())
    if d is None:
        return json.dumps({"error": f"Không tìm thấy dataset '{dataset_id}'"}, ensure_ascii=False)
    return json.dumps(
        {
            "id": d.id,
            "robot_id": d.robot_id,
            "task_id": d.task_id,
            "status": d.status,
            "note": d.note,
            "episodes": d.episodes,
            "frames": d.frames,
            "fps": d.fps,
            "cameras": d.cameras,
            "split": d.split,
            "data_check": d.data_check.model_dump() if d.data_check else None,
            "has_stats": d.stats is not None,
            "trained_runs": [r.model_dump() for r in d.trained_runs][:10],
        },
        ensure_ascii=False,
        default=str,
    )


@tool
def search_robots(keyword: str = "", in_scope_only: bool = True) -> str:
    """[Read-only] Tìm danh sách robot hiện có trong hệ thống theo từ khóa.

    Args:
        keyword: Từ khóa tìm trong id, name, kind hoặc ghi chú (tùy chọn).
        in_scope_only: Chỉ lấy robot thuộc phạm vi (in_scope=True, mặc định True).
    """
    if _dataset_repo is None or not hasattr(_dataset_repo, "list_robots"):
        return json.dumps({"error": "Repository chưa hỗ trợ list_robots", "robots": []}, ensure_ascii=False)
    items = _dataset_repo.list_robots(include_hidden=False)  # type: ignore[attr-defined]
    kw = keyword.strip().lower()
    matched = []
    for r in items:
        if in_scope_only and not r.in_scope:
            continue
        hay = f"{r.id} {r.name} {r.kind or ''} {r.notes or ''}".lower()
        if kw and kw not in hay:
            continue
        matched.append({
            "id": r.id,
            "name": r.name,
            "kind": r.kind,
            "in_scope": r.in_scope,
            "description": r.description,
            # Thiếu asset (vd. USD) thì chưa chạy sim được: trả rõ ở đây để agent không phải đoán từ tên robot.
            "assets_complete": r.assets_complete,
            "missing_assets": r.missing_assets,
            "n_datasets": r.n_datasets,
            "n_models": r.n_models,
        })
    return json.dumps({"total": len(matched), "robots": matched[:15]}, ensure_ascii=False)


@tool
def search_tasks(keyword: str = "", robot_id: str = "") -> str:
    """[Read-only] Tìm danh sách tác vụ (task) hiện có trong hệ thống theo từ khóa hoặc robot_id.

    Args:
        keyword: Từ khóa tìm trong id, name hoặc description (tùy chọn).
        robot_id: Lọc theo mã robot, vd. "franka_fr3" hoặc "yellowarm_orca_dual" (tùy chọn).
    """
    if _dataset_repo is None or not hasattr(_dataset_repo, "list_tasks"):
        return json.dumps({"error": "Repository chưa hỗ trợ list_tasks", "tasks": []}, ensure_ascii=False)
    items = _dataset_repo.list_tasks()  # type: ignore[attr-defined]
    kw = keyword.strip().lower()
    rid = robot_id.strip().lower()
    matched = []
    for t in items:
        if rid and (t.robot_id or "").lower() != rid:
            continue
        hay = f"{t.id} {t.name or ''} {t.robot_id or ''} {t.description or ''}".lower()
        if kw and not _matches(kw, hay):
            continue
        matched.append({
            "id": t.id,
            "name": t.name,
            "robot_id": t.robot_id,
            "status": t.status,
            "n_datasets": t.n_datasets,
            "n_evals": t.n_evals,
        })
    return json.dumps({"total": len(matched), "tasks": matched[:15]}, ensure_ascii=False)


@tool
def inspect_dataset_coverage(dataset_id: str) -> str:
    """[Read-only] Kiểm tra độ phủ yếu tố môi trường (edge case, cặp tổ hợp thiếu, độ đồng đều) và danh sách đối tượng của một dataset.

    Args:
        dataset_id: Mã bộ dữ liệu, vd. "franka_shelf_standard_set_v1".
    """
    if _dataset_repo is None:
        return json.dumps({"error": "Repository chưa được cấu hình"}, ensure_ascii=False)
    d = _dataset_repo.get_dataset(dataset_id.strip())
    if d is None:
        return json.dumps({"error": f"Không tìm thấy dataset '{dataset_id}'"}, ensure_ascii=False)
    cov = d.coverage or {}
    env = cov.get("environment") if isinstance(cov, dict) else None
    objs = cov.get("objects") if isinstance(cov, dict) else None
    lines = [f"Dataset {d.id} ({d.episodes} ep, {d.frames} frame, split={d.split or '—'}, robot={d.robot_id or '—'}, task={d.task_id or '—'})."]
    if env:
        s = env["summary"]
        lines.append(
            f"- Độ phủ tổ hợp: {s['full_pct']}% ({s['full_covered']}/{s['full_total']}) · "
            f"Cặp 2-wise: {s['pairwise_pct']}% ({s['pairwise_covered']}/{s['pairwise_total']}) · "
            f"Đồng đều: {s['uniformity_pct']}%."
        )
        diff_str = ", ".join(f"{x['label']}: {x['count']} ({x['pct']}%)" for x in env.get("difficulty", []))
        lines.append(f"- Phân tầng độ khó: {diff_str}.")
        zeros = [
            " + ".join(f"{t['label']}:{t['bucket']}" for t in m["tags"])
            for m in env.get("missing_combinations", [])
            if m.get("count", 0) == 0
        ][:5]
        if zeros:
            lines.append(f"- Tổ hợp đang trống (0 ep): {'; '.join(zeros)}.")
    if objs:
        lines.append(f"- Đối tượng ({len(objs)} món): {', '.join(o['name'] for o in objs)}.")
    return json.dumps(
        {
            "id": d.id,
            "episodes": d.episodes,
            "summary_text": "\n".join(lines),
            "summary": env["summary"] if env else None,
            "difficulty": env.get("difficulty") if env else None,
            "n_objects": len(objs) if objs else 0,
        },
        ensure_ascii=False,
    )

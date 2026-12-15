"""Tool read-only để agent tra cứu các lượt đánh giá pipeline, tiến độ job và chi tiết lỗi từng stage."""

from __future__ import annotations

import json
from typing import Any

from langchain_core.tools import tool

from src.agents.tools.hints import SEE_ALSO
from src.models.flow import FlowService, ShelfEvalSummary
from src.models.review import Gate1Checker, PipelineBuilder, ReviewDesk
from src.models.training import JobLogReader, JobSummary, StudioReader
from src.services.static_fix import fix_kind, fix_plan

_flow_service: FlowService | None = None
_gate1_checker: Gate1Checker | None = None
_pipeline_builder: PipelineBuilder | None = None
_review_desk: ReviewDesk | None = None
_studio_reader: StudioReader | None = None
_job_log_reader: JobLogReader | None = None


def set_pipeline_tools_services(
    *,
    flow_service: FlowService | None = None,
    gate1_checker: Gate1Checker | None = None,
    pipeline_builder: PipelineBuilder | None = None,
    review_desk: ReviewDesk | None = None,
    studio_reader: StudioReader | None = None,
    job_log_reader: JobLogReader | None = None,
) -> None:
    """Tiêm service từ composition root (`src/main.py`) hoặc test fixture."""
    global _flow_service, _gate1_checker, _pipeline_builder, _review_desk, _studio_reader, _job_log_reader
    if flow_service is not None:
        _flow_service = flow_service
    if gate1_checker is not None:
        _gate1_checker = gate1_checker
    if pipeline_builder is not None:
        _pipeline_builder = pipeline_builder
    if review_desk is not None:
        _review_desk = review_desk
    if studio_reader is not None:
        _studio_reader = studio_reader
    if job_log_reader is not None:
        _job_log_reader = job_log_reader


def reset_pipeline_tools_services() -> None:
    global _flow_service, _gate1_checker, _pipeline_builder, _review_desk, _studio_reader, _job_log_reader
    _flow_service = None
    _gate1_checker = None
    _pipeline_builder = None
    _review_desk = None
    _studio_reader = None
    _job_log_reader = None


def _job_models(job: JobSummary) -> list[str]:
    p = job.params or {}
    mids: list[str] = []
    if isinstance(p.get("model_id"), str):
        mids.append(p["model_id"])
    models = p.get("models")
    if isinstance(models, dict):
        for v in models.values():
            if isinstance(v, str):
                mids.append(v)
    return mids


def _job_stage(job: JobSummary) -> str | None:
    p = job.params or {}
    if job.type == "shelfeval":
        return "final" if p.get("split") == "test" else "dev"
    if job.type == "simtest":
        return "dev"
    if job.type == "gate2":
        return "jetson"
    return None


def _summarize_eval(s: ShelfEvalSummary | None) -> dict[str, Any] | None:
    if s is None:
        return None
    return {
        "benchmark": s.benchmark,
        "split": s.split,
        "outcome": getattr(s, "outcome", None),
        "passed_suites": s.passed,
        "supported_suites": s.supported,
        "overall_rate": s.overall_rate,
        "infer_ms_mean": s.infer_ms_mean,
        "vram_peak_gib": s.vram_peak_gib,
        "robustness_delta": s.robustness_delta,
    }


@tool
def list_pipeline_runs(model_id: str | None = None, limit: int = 20) -> str:
    """[READ-ONLY — không chạy GPU] CHỈ ĐỌC danh sách các lượt đánh giá pipeline (Static → Noise Dev → Jetson → Final → Duyệt) và tiến độ job. DÙNG KHI user hỏi tiến độ chung hoặc liệt kê các lần đánh giá.

    Args:
        model_id: Lọc theo tên checkpoint (tìm gần đúng không phân biệt hoa thường), hoặc None để lấy tất cả.
        limit: Số lượt tối đa trả về (mặc định 20).
    """
    if _flow_service is None:
        raise RuntimeError("FlowService chưa được cấu hình trên máy chủ này")

    st = _flow_service.shelf_status()
    jobs = _studio_reader.list_jobs() if _studio_reader is not None else []
    reviews = {r.model_id: r for r in (_review_desk.queue() if _review_desk is not None else [])}
    model_types = {m.id: m.model_type for m in (_studio_reader.list_models() if _studio_reader is not None else [])}

    jobs_by_model: dict[str, dict[str, JobSummary]] = {}
    for j in jobs:
        st_key = _job_stage(j)
        if not st_key:
            continue
        for mid in _job_models(j):
            bucket = jobs_by_model.setdefault(mid, {})
            if st_key not in bucket or j.id > bucket[st_key].id:
                bucket[st_key] = j

    run_ids: list[str] = []
    seen: set[str] = set()
    for e in st.evaluated:
        mid = e.model_id or "expert"
        if mid not in seen:
            seen.add(mid)
            run_ids.append(mid)
    for mid in jobs_by_model:
        if mid not in seen:
            seen.add(mid)
            run_ids.append(mid)

    if model_id:
        q = model_id.strip().lower()
        run_ids = [r for r in run_ids if q in r.lower()]

    out: list[dict[str, Any]] = []
    for mid in run_ids[: max(1, min(limit, 50))]:
        evals = _flow_service.shelf_evals(None if mid == "expert" else mid, 0.8)
        dev_sum = next((x for x in reversed(evals) if x.split == "dev"), None)
        test_sum = next((x for x in reversed(evals) if x.split == "test"), None)
        rev = reviews.get(mid)
        mjobs = jobs_by_model.get(mid, {})

        def _jinfo(k: str) -> dict[str, Any] | None:
            jb = mjobs.get(k)
            return {"job_id": jb.id, "status": jb.status, "name": jb.name} if jb else None

        out.append({
            "model_id": mid,
            "model_type": "scripted expert" if mid == "expert" else model_types.get(mid, "?"),
            "stage1_static": {
                "status": rev.gate1_status if rev else None,
                "warnings": rev.gate1_warnings if rev else 0,
                "failed": rev.gate1_failed if rev else 0,
            },
            "stage2_noise_dev": {
                "summary": _summarize_eval(dev_sum),
                "latest_job": _jinfo("dev"),
            },
            "stage3_jetson": {
                "verdict": rev.gate2_verdict if rev else None,
                "latest_job": _jinfo("jetson"),
            },
            "stage4_noise_final": {
                "summary": _summarize_eval(test_sum),
                "latest_job": _jinfo("final"),
            },
            "stage5_review": rev.latest.decision if rev and rev.latest else None,
        })

    result: dict[str, Any] = {"count": len(out), "runs": out}
    if model_id and not out:
        # Rỗng ở đây chỉ nghĩa là chưa có lượt đánh giá pipeline: model nhỏ hay đọc thành "checkpoint không có dữ liệu".
        # Ghi chú chỉ thẳng tool đọc chi tiết của MỘT checkpoint để bước suy luận gọi tiếp thay vì kết luận.
        result[SEE_ALSO] = (
            f"Chưa có lượt đánh giá pipeline nào cho '{model_id}'; đây KHÔNG phải kết luận về checkpoint. "
            "Kết quả kiểm tra tĩnh (stage 1) và các stage của checkpoint: get_pipeline_stage_detail(model_id, stage='all'). "
            "Ngữ cảnh là tác vụ 'Lấy hàng từ kệ, telemetry lỗi' (shelfpicking_local_data) thì gọi "
            f"shelf_local_eval_summary(model_id='{model_id}')."
        )
    return json.dumps(result, ensure_ascii=False)


@tool
def get_pipeline_stage_detail(model_id: str, stage: str = "all") -> str:
    """[READ-ONLY — không chạy GPU] CHỈ ĐỌC chi tiết từng stage đã chạy (lỗi/cảnh báo Static Check, tỉ lệ đạt từng suite, failure_counts, log job) để giải thích vì sao checkpoint chưa đạt và đề xuất cách sửa. KHÔNG dùng `start_checkpoint_check` cho việc này.

    Args:
        model_id: Mã checkpoint chính xác (vd. `test-training-1/002000`).
        stage: `"1"`/`"static"`, `"2"`/`"dev"`, `"3"`/`"jetson"`, `"4"`/`"final"`, `"5"`/`"review"`, hoặc `"all"`.
    """
    st_norm = stage.strip().lower()
    want_all = st_norm in ("all", "")
    result: dict[str, Any] = {"model_id": model_id}

    if (want_all or st_norm in ("1", "static", "s1")) and _gate1_checker is not None:
        g1 = _gate1_checker.check(model_id)
        if g1 is None:
            result["stage1_static"] = {"error": f"Không tìm thấy model '{model_id}'"}
        else:
            result["stage1_static"] = {
                "passed": g1.passed,
                "checks": [
                    {
                        "name": c.name,
                        "label": c.label,
                        "status": c.status,
                        "reason": c.reason,
                        "next_step": c.next_step,
                        # loại cách sửa theo luật cố định (src/services/static_fix.py): relink / fix_data / fix_robot /
                        # fix_export; null khi đạt hoặc bỏ qua
                        "fix_kind": fix_kind(c.name, c.status, c.reason),
                    }
                    for c in g1.checks
                ],
            }
            result["stage1_static"]["fix_plan"] = fix_plan(result["stage1_static"]["checks"])

    jobs = _studio_reader.list_jobs() if _studio_reader is not None else []
    model_jobs = [j for j in jobs if model_id in _job_models(j)]

    def _latest_job_detail(stage_key: str) -> dict[str, Any] | None:
        matched = [j for j in model_jobs if _job_stage(j) == stage_key]
        if not matched:
            return None
        latest = max(matched, key=lambda x: x.id)
        info: dict[str, Any] = {
            "job_id": latest.id,
            "status": latest.status,
            "name": latest.name,
            "exit_code": latest.exit_code,
        }
        if _studio_reader is not None and latest.status in ("failed", "error", "interrupted", "running"):
            detail = _studio_reader.get_job(latest.id)
            tail = getattr(detail, "log_tail", None) if detail else None
            if tail:
                info["log_tail"] = tail[-15:]
            elif latest.log:
                from pathlib import Path
                lp = Path(latest.log)
                if lp.is_file():
                    info["log_tail"] = lp.read_text(encoding="utf-8", errors="replace").splitlines()[-15:]
        return info

    if (want_all or st_norm in ("2", "dev", "s2")) and _flow_service is not None:
        evals = _flow_service.shelf_evals(None if model_id == "expert" else model_id, 0.8)
        dev_sum = next((x for x in reversed(evals) if x.split == "dev"), None)
        failure_counts: dict[str, int] = {}
        if dev_sum is not None:
            try:
                ann = _flow_service.shelf_annotations(dev_sum.benchmark, None if model_id == "expert" else model_id, False)
                failure_counts = ann.failure_counts
            except Exception:
                pass
        result["stage2_noise_dev"] = {
            "summary": _summarize_eval(dev_sum),
            "failure_counts": failure_counts,
            "suites": [
                {
                    "suite": su.suite,
                    "state": su.state,
                    "passed": su.k,
                    "total": su.n,
                    "rate": su.rate,
                    "handoffs": su.handoffs,
                    "wrong_item": su.wrong_item,
                    "dropped": su.dropped,
                    "dragged": su.dragged,
                }
                for su in (dev_sum.suites if dev_sum else [])
            ],
            "latest_job": _latest_job_detail("dev"),
        }

    if (want_all or st_norm in ("3", "jetson", "s3")) and _pipeline_builder is not None:
        pl = _pipeline_builder.build(model_id)
        g2 = next((s for s in pl.steps if s.key == "gate2"), None) if pl else None
        result["stage3_jetson"] = {
            "status": g2.status if g2 else None,
            "summary": g2.summary if g2 else None,
            "latest_job": _latest_job_detail("jetson"),
        }

    if (want_all or st_norm in ("4", "final", "s4")) and _flow_service is not None:
        evals = _flow_service.shelf_evals(None if model_id == "expert" else model_id, 0.8)
        test_sum = next((x for x in reversed(evals) if x.split == "test"), None)
        result["stage4_noise_final"] = {
            "summary": _summarize_eval(test_sum),
            "suites": [
                {
                    "suite": su.suite,
                    "state": su.state,
                    "passed": su.k,
                    "total": su.n,
                    "rate": su.rate,
                }
                for su in (test_sum.suites if test_sum else [])
            ],
            "latest_job": _latest_job_detail("final"),
        }

    if (want_all or st_norm in ("5", "review", "s5")) and _review_desk is not None:
        history = _review_desk.history(model_id)
        result["stage5_review"] = [
            {"decision": d.decision, "reviewer": d.reviewer, "at": d.at, "reason": d.reason}
            for d in history[:5]
        ]

    if "error" in (result.get("stage1_static") or {}):
        # Checkpoint ngoài kho model của pipeline (vd. checkpoint tác vụ shelfpicking_local_data có kết quả riêng):
        # "không tìm thấy" ở đây không phải "không có dữ liệu", chỉ tool đọc đúng nguồn như ghi chú của list_pipeline_runs.
        result[SEE_ALSO] = (
            f"'{model_id}' không có trong kho model của pipeline; đây KHÔNG phải kết luận là checkpoint không có dữ liệu. "
            "Ngữ cảnh là tác vụ 'Lấy hàng từ kệ, telemetry lỗi' (shelfpicking_local_data) thì gọi ngay "
            f"shelf_local_eval_summary(model_id='{model_id}'): kết quả của checkpoint đó nằm ở tool này. "
            "Ngoài ra, nếu nghi sai tên checkpoint: list_models(keyword=...)."
        )
    return json.dumps(result, ensure_ascii=False)


@tool
def list_models(robot_id: str | None = None, keyword: str | None = None, limit: int = 30) -> str:
    """[READ-ONLY — không chạy GPU] CHỈ ĐỌC danh sách checkpoint / model đã có trong kho: mã checkpoint, loại model, robot,
    dataset đã train, val_loss, số lượt đánh giá. DÙNG KHI user hỏi có những model / checkpoint nào, checkpoint nào mới nhất
    hoặc val_loss thấp nhất. val_loss chỉ là số đo lúc train, KHÔNG phải tỉ lệ thành công trong sim.

    Args:
        robot_id: Lọc theo robot (vd. `franka_fr3`), hoặc None để lấy tất cả.
        keyword: Lọc gần đúng theo mã checkpoint / tên / dataset (không phân biệt hoa thường), hoặc None.
        limit: Số checkpoint tối đa trả về (mặc định 30).
    """
    if _studio_reader is None:
        raise RuntimeError("StudioReader chưa được cấu hình trên máy chủ này")
    models = _studio_reader.list_models(robot=robot_id)
    if keyword:
        kw = keyword.lower()
        models = [m for m in models if any(kw in (v or "").lower() for v in (m.id, m.name, m.dataset_id))]
    rows = [
        {
            "model_id": m.id,
            "model_type": m.model_type,
            "robot_id": m.robot_id,
            "dataset_id": m.dataset_id,
            "val_loss": m.val_loss,
            "status": m.status,
            "n_evals": m.n_evals,
        }
        for m in models[: max(1, int(limit))]
    ]
    return json.dumps(
        {
            "total": len(models),
            "count": len(rows),
            "models": rows,
            "note": "val_loss là số đo lúc train, KHÔNG phải tỉ lệ thành công: không gọi checkpoint nào là tốt nhất "
            "chỉ vì val_loss thấp; muốn so độ tốt thì đọc kết quả đánh giá (vd. shelf_local_eval_summary).",
            # Bản sau benchmark 05/12: model đọc `status: final` thành "đã duyệt" và `n_evals` thành tỉ lệ đạt.
            SEE_ALSO: "status là loại bản lưu (final / custom), KHÔNG phải trạng thái duyệt hay đánh giá. Hàng chờ duyệt, "
            "các bước đã qua, lượt đánh giá và tỉ lệ đạt: list_pipeline_runs (rỗng = chưa có lượt đánh giá nào).",
        },
        ensure_ascii=False,
    )


@tool
def list_jobs(status: str | None = None, job_type: str | None = None, limit: int = 20) -> str:
    """[READ-ONLY — không chạy GPU] CHỈ ĐỌC danh sách job (sinh dữ liệu, huấn luyện, đánh giá…), mới nhất trước: số hiệu,
    loại, trạng thái, thời điểm, exit code, checkpoint liên quan. DÙNG KHI user hỏi job nào đang chạy / đang lỗi / vừa xong
    mà chưa nêu số hiệu job; muốn log và nguyên nhân lỗi của một job thì gọi tiếp `get_job_detail`.

    Args:
        status: Lọc theo trạng thái: queued / running / succeeded / failed / cancelled / interrupted, hoặc None.
        job_type: Lọc theo loại job (vd. train, shelfeval, gate2), hoặc None.
        limit: Số job tối đa trả về (mặc định 20).
    """
    if _studio_reader is None:
        raise RuntimeError("StudioReader chưa được cấu hình trên máy chủ này")
    jobs = sorted(_studio_reader.list_jobs(), key=lambda j: j.id, reverse=True)
    if status:
        jobs = [j for j in jobs if (j.status or "") == status]
    if job_type:
        jobs = [j for j in jobs if (j.type or "") == job_type]
    counts: dict[str, int] = {}
    for j in jobs:
        counts[j.status or "unknown"] = counts.get(j.status or "unknown", 0) + 1
    rows = [
        {
            "job_id": j.id,
            "type": j.type,
            "name": j.name,
            "status": j.status,
            "created": j.created,
            "ended": j.ended,
            "exit_code": j.exit_code,
            "model_ids": _job_models(j),
        }
        for j in jobs[: max(1, int(limit))]
    ]
    return json.dumps({"total": len(jobs), "count": len(rows), "by_status": counts, "jobs": rows}, ensure_ascii=False)


@tool
def get_model_training_info(model_id: str) -> str:
    """[READ-ONLY — không chạy GPU] CHỈ ĐỌC thông tin huấn luyện của checkpoint (kiến trúc, val_loss, dataset gốc & số episode, số bước train, các checkpoint anh em cùng run). DÙNG KHI phân tích vì sao model yếu, thiếu dữ liệu hoặc bị overfit.

    Args:
        model_id: Mã checkpoint (vd. `standard-run-2026-12-02-2028/020000`).
    """
    if _studio_reader is None:
        raise RuntimeError("StudioReader chưa được cấu hình trên máy chủ này")
    detail = _studio_reader.get_model(model_id)
    if detail is None:
        return json.dumps({"error": f"Không tìm thấy checkpoint '{model_id}'"}, ensure_ascii=False)
    m = detail.model
    ds = _studio_reader.get_dataset(m.dataset_id) if m.dataset_id else None
    run_prefix = model_id.split("/")[0] if "/" in model_id else model_id
    all_models = _studio_reader.list_models()
    summary = next((x for x in all_models if x.id == model_id), None)
    siblings = [
        {"model_id": x.id, "val_loss": x.val_loss}
        for x in all_models
        if x.id == model_id or x.id.startswith(f"{run_prefix}/")
    ]
    train_jobs = [
        {
            "job_id": j.id,
            "status": j.status,
            "steps": (j.params or {}).get("steps"),
            "batch_size": (j.params or {}).get("batch_size"),
            "init": (j.params or {}).get("init"),
        }
        for j in _studio_reader.list_jobs()
        if j.type == "train" and (j.params or {}).get("run") == run_prefix
    ]
    return json.dumps(
        {
            "model_id": m.id,
            "model_type": m.model_type,
            "robot_id": m.robot_id,
            "val_loss": summary.val_loss if summary else None,
            "dataset": {
                "id": m.dataset_id,
                "episodes": ds.episodes if ds else None,
                "task_id": ds.task_id if ds else None,
            },
            "training_jobs": train_jobs[-3:],
            "sibling_checkpoints": siblings,
        },
        ensure_ascii=False,
    )


@tool
def get_checkpoint_history(model_id: str) -> str:
    """[READ-ONLY — không chạy GPU] CHỈ ĐỌC lịch sử tiến hóa, nguồn gốc dataset/checkpoint cha, so sánh các checkpoint
    anh em cùng run (val_loss + tỉ lệ sim) và ghi chú kỹ thuật của kỹ sư. DÙNG KHI user nhờ AI đánh giá tổng thể
    checkpoint hoặc so với các bản trước.

    Args:
        model_id: Mã checkpoint (vd. `standard-run-2026-12-02-2028/020000`).
    """
    if _studio_reader is None:
        raise RuntimeError("StudioReader chưa được cấu hình trên máy chủ này")
    detail = _studio_reader.get_model(model_id)
    if detail is None:
        return json.dumps({"error": f"Không tìm thấy checkpoint '{model_id}'"}, ensure_ascii=False)
    m = detail.model
    ds = _studio_reader.get_dataset(m.dataset_id) if m.dataset_id else None
    run_prefix = model_id.split("/")[0] if "/" in model_id else model_id

    siblings = []
    for x in _studio_reader.list_models():
        if x.id == model_id or x.id.startswith(f"{run_prefix}/"):
            latest_dev = None
            if _flow_service is not None:
                dev_ev = [e for e in _flow_service.shelf_evals(x.id, 0.8) if e.split == "dev"]
                latest_dev = dev_ev[-1] if dev_ev else None
            siblings.append({
                "model_id": x.id,
                "val_loss": x.val_loss,
                "dev_passed": latest_dev.passed if latest_dev else None,
                "dev_supported": latest_dev.supported if latest_dev else None,
                "dev_rate": latest_dev.overall_rate if latest_dev else None,
                "dev_outcome": getattr(latest_dev, "outcome", None) if latest_dev else None,
            })

    parent_model_id = None
    for j in _studio_reader.list_jobs():
        p = j.params or {}
        if j.type == "train" and p.get("run") == run_prefix and isinstance(p.get("init_model_id"), str):
            parent_model_id = p["init_model_id"]

    from src.services.review_service import ReviewDeskService

    notes = _review_desk.notes(model_id) if isinstance(_review_desk, ReviewDeskService) else []
    reviews = (
        [{"decision": d.decision, "reviewer": d.reviewer, "at": d.at, "reason": d.reason} for d in _review_desk.history(model_id)[:5]]
        if _review_desk is not None
        else []
    )
    return json.dumps(
        {
            "model_id": m.id,
            "model_type": m.model_type,
            "dataset": {"id": ds.id, "episodes": ds.episodes, "task_id": ds.task_id} if ds else None,
            "parent_model_id": parent_model_id,
            "siblings": siblings,
            "notes": notes[:10],
            "review_history": reviews,
        },
        ensure_ascii=False,
    )


def _compact_params(params: Any) -> Any:
    """Tham số job gọn cho LLM: danh sách `episodes` (job train: cả `validation.episodes`) thành số lượng, bỏ `_trace`.
    Job train TurboVLA thật có `params` 9,7 KB, phần lớn là chỉ số episode, tức vài nghìn token mỗi lần đọc một job mà
    không câu hỏi nào cần (review PR #86)."""
    if not isinstance(params, dict):
        return params
    out: dict[str, Any] = {}
    for key, value in params.items():
        if key == "_trace":
            continue
        if key == "episodes" and isinstance(value, list):
            out["episodes_count"] = len(value)
        else:
            out[key] = _compact_params(value)
    return out


@tool
def get_job_detail(job_id: int) -> str:
    """[READ-ONLY — không chạy GPU] Đọc MỘT job (sinh dữ liệu, huấn luyện, đánh giá…): loại, trạng thái, tham số, thời điểm,
    exit code, kết quả và ~40 dòng log cuối. DÙNG KHI user hỏi job đang xem chạy tới đâu, vì sao lỗi / bị ngắt.

    Args:
        job_id: Số hiệu job (vd. 42).
    """
    if _studio_reader is None:
        raise RuntimeError("StudioReader chưa được cấu hình trên máy chủ này")
    job = _studio_reader.get_job(int(job_id))
    if job is None:
        return json.dumps({"error": f"Không tìm thấy job {job_id}"}, ensure_ascii=False)
    log_tail: list[str] = []
    if _job_log_reader is not None:
        try:
            log_tail = _job_log_reader.tail_log(int(job_id), 40).lines
        except Exception:  # log mất / đang ghi: vẫn trả phần còn lại của job
            log_tail = []
    return json.dumps(
        {
            "job_id": job.id,
            "type": job.type,
            "name": job.name,
            "status": job.status,
            "params": _compact_params(job.params),
            "created": job.created,
            "started": job.started,
            "ended": job.ended,
            "exit_code": job.exit_code,
            "result": job.result,
            "log_tail": log_tail,
        },
        ensure_ascii=False,
        default=str,
    )

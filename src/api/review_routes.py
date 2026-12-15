"""Route cổng 1 và duyệt (roadmap D3, D4) — hợp đồng ở `src/models/review.py`.

Id của model có dấu `/` (ví dụ `run-0715/ckpt-15`) nên truyền bằng query `model_id`, như `GET /api/model-detail?id=`
của app cũ. Route mỏng: nhận tham số, gọi service qua `Depends`, đổi lỗi nghiệp vụ thành mã HTTP.
"""

from fastapi import APIRouter, Depends, HTTPException, Query, Request, Response
from pydantic import BaseModel

from src.api.deps import (
    Viewer,
    get_access_guard,
    get_ci_pipeline,
    get_dataset_repository,
    get_flow_service,
    get_gate1_checker,
    get_identity,
    get_pipeline_builder,
    get_review_desk,
    get_review_evidence,
    get_studio_reader,
    get_viewer,
)
from src.api.training_routes import studio_unavailable_http
from src.config import get_settings
from src.models.access import AccessGuard
from src.models.auth import (
    DEMO_MAX_TRAIN_BATCH,
    DEMO_MAX_TRAIN_STEPS,
    TERMS_TEXT,
    TERMS_VERSION,
    AccountRoleUpdateBody,
    AccountSummary,
    AuthError,
    Features,
    Identity,
    LoginRequest,
    OtpRequestBody,
    OtpRequestResponse,
    OtpVerifyBody,
    TermsInfo,
)
from src.models.flow import CiPipeline, CiPipelineRequest, CiPipelineResponse, FlowService
from src.models.review import (
    ApprovalEvidence,
    Gate1Checker,
    Gate1Result,
    Pipeline,
    PipelineBuilder,
    ReviewDecision,
    ReviewDecisionRequest,
    ReviewDesk,
    ReviewEvidenceReader,
    ReviewQueueItem,
)
from src.models.training import DatasetRepository, StudioActionError, StudioReader, StudioUnavailableError

router = APIRouter(tags=["review"])


@router.get("/gate1", response_model=Gate1Result)
def gate1_result(
    model_id: str = Query(min_length=1), checker: Gate1Checker = Depends(get_gate1_checker)
) -> Gate1Result:
    """Chạy cổng 1 (không sim) cho một model: từng kiểm tra kèm trạng thái, lý do, bước nên làm."""
    try:
        result = checker.check(model_id)
    except StudioUnavailableError as exc:  # DB Training chưa sẵn sàng: mã lỗi cho người dùng, chi tiết ở log host
        raise studio_unavailable_http(exc) from exc
    if result is None:
        raise HTTPException(status_code=404, detail="model not found")
    return result


@router.get("/pipeline", response_model=Pipeline)
def pipeline(model_id: str = Query(min_length=1), builder: PipelineBuilder = Depends(get_pipeline_builder)) -> Pipeline:
    """Pipeline của checkpoint: kiểm tra dữ liệu → cổng 1 → cổng 2 → duyệt, dừng ở bước đầu tiên không đạt."""
    try:
        result = builder.build(model_id)
    except StudioUnavailableError as exc:  # DB Training chưa sẵn sàng: mã lỗi cho người dùng, chi tiết ở log host
        raise studio_unavailable_http(exc) from exc
    if result is None:
        raise HTTPException(status_code=404, detail="model not found")
    return result


@router.get("/reviews", response_model=list[ReviewQueueItem])
def review_queue(desk: ReviewDesk = Depends(get_review_desk), who: Viewer = Depends(get_viewer)) -> list[ReviewQueueItem]:
    """Hàng chờ duyệt: model người gọi xem được kèm tóm tắt cổng 1 và quyết định gần nhất; chưa có quyết định lên trước."""
    try:
        return who.visible("model", desk.queue(), key=lambda i: i.model_id)
    except StudioUnavailableError as exc:  # DB Training chưa sẵn sàng: mã lỗi cho người dùng, chi tiết ở log host
        raise studio_unavailable_http(exc) from exc


@router.get("/reviews/decisions", response_model=list[ReviewDecision])
def review_history(
    model_id: str = Query(min_length=1), desk: ReviewDesk = Depends(get_review_desk), who: Viewer = Depends(get_viewer)
) -> list[ReviewDecision]:
    """Lịch sử quyết định của một model, mới nhất lên trước."""
    who.must_see("model", model_id)
    try:
        return desk.history(model_id)
    except StudioUnavailableError as exc:
        raise studio_unavailable_http(exc) from exc


@router.post("/reviews/decisions", response_model=ReviewDecision)
def record_decision(
    body: ReviewDecisionRequest,
    identity: Identity = Depends(get_identity),
    desk: ReviewDesk = Depends(get_review_desk),
    guard: AccessGuard = Depends(get_access_guard),
    evidence: ReviewEvidenceReader | None = Depends(get_review_evidence),
) -> ReviewDecision:
    """Reviewer ghi Đồng ý / Từ chối / Vượt cảnh báo. Chỉ ghi quyết định, không gửi lệnh tới robot (NFR1).

    Vai trò lấy từ `get_identity`: header X-Role ở chế độ dev, email đăng nhập ở chế độ cloudflare. Khi có đăng nhập,
    tên người duyệt được ghi là email đăng nhập, không phải tên gõ trong form (lịch sử duyệt là bằng chứng)."""
    # Bằng chứng theo tác vụ của checkpoint: cùng hàm với GET /reviews/evidence mà mọi nút Duyệt đọc, nên nút sáng thì ở
    # đây nhận. Desk giả (test thay `get_review_desk`, không có `gate1`) thì bỏ qua như trước.
    if evidence is not None and getattr(desk, "gate1", None) is not None and body.decision == "approve":
        ev = evidence.evidence(body.model_id)
        if ev is None:
            raise HTTPException(status_code=404, detail="model not found")
        if ev.blockers:
            raise HTTPException(status_code=409, detail="Chưa thể duyệt lên robot thật: " + "; ".join(ev.blockers))

    if identity.email:
        body = body.model_copy(update={"reviewer": identity.email})
    guard.note(kind="model", target=body.model_id, decision=body.decision)
    # Người duyệt theo nhóm sở hữu checkpoint (spec 010 luật 7); chế độ dev giữ công tắc vai trò.
    role = "reviewer" if guard.can_review(identity, body.model_id) else "engineer"
    if guard.enforced(identity) and role != "reviewer":
        raise HTTPException(status_code=403, detail="Chỉ người duyệt của nhóm sở hữu checkpoint này (hoặc admin) ghi được quyết định")
    try:
        return desk.decide(body, role)
    except StudioActionError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.detail) from exc
    except StudioUnavailableError as exc:  # DB Training chưa sẵn sàng: mã lỗi cho người dùng, chi tiết ở log host
        raise studio_unavailable_http(exc) from exc


@router.get("/features", response_model=Features)
def features() -> Features:
    """Tính năng của bản đang chạy (`DEMO_MODE`): giao diện làm mờ thêm tác vụ, sinh / tải dataset trên bản demo."""
    s = get_settings()
    if not s.demo_mode:
        return Features(demo=False, auth_mode=s.auth_mode)
    return Features(
        demo=True,
        auth_mode=s.auth_mode,
        gpu_minutes=s.demo_gpu_minutes,
        max_gpu_jobs=s.demo_max_gpu_jobs,
        max_train_steps=DEMO_MAX_TRAIN_STEPS,
        max_train_batch=DEMO_MAX_TRAIN_BATCH,
    )


@router.get("/me", response_model=Identity)
def who_am_i(identity: Identity = Depends(get_identity), guard: AccessGuard = Depends(get_access_guard)) -> Identity:
    """Người đang dùng app, vai trò và nhóm: giao diện dùng để hiện email đăng nhập và mở / khóa màn duyệt.

    Khi có đăng nhập, vai trò lấy từ nhóm (spec 010): người duyệt / quản lý ở ít nhất một nhóm, hoặc admin, là
    `reviewer`; còn quyền duyệt từng checkpoint vẫn kiểm theo nhóm của checkpoint lúc ghi quyết định."""
    if not guard.enforced(identity):
        return identity
    mine = guard.my_groups(identity)
    reviewer = identity.admin or any(g.role in ("reviewer", "manager") for g in mine)
    return identity.model_copy(update={"groups": mine, "role": "reviewer" if reviewer else "engineer"})


@router.get("/reviews/evidence", response_model=ApprovalEvidence)
def review_evidence(
    model_id: str = Query(min_length=1),
    threshold: float = Query(default=80.0, gt=0, lt=100, description="ngưỡng success (%)"),
    evidence: ReviewEvidenceReader | None = Depends(get_review_evidence),
) -> ApprovalEvidence:
    """Bằng chứng duyệt của checkpoint theo tác vụ của nó: Static → Noise Check (Dev) → Jetson → Final Test, cùng một bộ
    thử, kèm lý do chưa Đồng ý được. Mọi nút Duyệt đọc ở đây; `POST /reviews/decisions` chặn đúng theo `blockers`."""
    if evidence is None:
        raise HTTPException(status_code=503, detail="dịch vụ bằng chứng duyệt chưa nối")
    try:
        out = evidence.evidence(model_id, threshold / 100)
    except StudioUnavailableError as exc:
        raise studio_unavailable_http(exc) from exc
    if out is None:
        raise HTTPException(status_code=404, detail="model not found")
    return out


@router.get("/reviews/evidence-all", response_model=list[ApprovalEvidence])
def review_evidence_all(
    model_id: list[str] | None = Query(default=None, description="checkpoint cần lấy; bỏ trống = mọi checkpoint đã đánh giá"),
    threshold: float = Query(default=80.0, gt=0, lt=100, description="ngưỡng success (%)"),
    evidence: ReviewEvidenceReader | None = Depends(get_review_evidence),
) -> list[ApprovalEvidence]:
    """Bằng chứng duyệt của nhiều checkpoint trong một lần gọi, cùng hàm với `GET /reviews/evidence`: Tổng quan, Duyệt,
    Model và khay trạng thái đọc ở đây để nói cùng một câu với màn Pipeline. Checkpoint không tìm thấy thì bỏ qua."""
    if evidence is None:
        return []
    try:
        ids = list(dict.fromkeys(model_id)) if model_id else evidence.evaluated_models()
        found = (evidence.evidence(m, threshold / 100) for m in ids)
        return [e for e in found if e is not None]
    except StudioUnavailableError as exc:
        raise studio_unavailable_http(exc) from exc


@router.get("/reviews/evidence-models", response_model=list[str])
def review_evidence_models(evidence: ReviewEvidenceReader | None = Depends(get_review_evidence)) -> list[str]:
    """Checkpoint đã có kết quả đánh giá ở bất kỳ tác vụ nào, hoặc đang có job đánh giá: các dòng của màn Pipeline."""
    if evidence is None:
        return []
    try:
        return evidence.evaluated_models()
    except StudioUnavailableError as exc:
        raise studio_unavailable_http(exc) from exc


@router.post("/auth/login", response_model=Identity)
def auth_login(body: LoginRequest, request: Request, response: Response) -> Identity:
    """Đăng nhập bằng một trong hai tài khoản cố định khi `AUTH_MODE=fixed`."""
    resolver = getattr(request.app.state, "identity", None)
    authenticate = getattr(resolver, "authenticate", None)
    issue_token = getattr(resolver, "issue_token", None)
    if not callable(authenticate) or not callable(issue_token):
        raise HTTPException(status_code=400, detail="Chế độ đăng nhập tài khoản cố định chưa bật")
    try:
        identity = authenticate(body.username, body.password)
    except AuthError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.detail) from exc
    token = issue_token(identity)
    ttl = getattr(resolver, "ttl_seconds", 7 * 24 * 3600)
    response.set_cookie(
        key="gt_session",
        value=token,
        max_age=ttl,
        httponly=True,
        samesite="lax",
        path="/",
    )
    return identity


@router.post("/auth/logout")
def auth_logout(response: Response) -> dict[str, bool]:
    """Xóa cookie phiên đăng nhập."""
    response.delete_cookie(key="gt_session", path="/")
    return {"ok": True}


@router.post("/auth/otp/request", response_model=OtpRequestResponse)
def auth_otp_request(body: OtpRequestBody, request: Request) -> OtpRequestResponse:
    """Gửi mã OTP 6 chữ số tới email khi `AUTH_MODE=otp` (tự tạo tài khoản sau khi xác thực)."""
    resolver = getattr(request.app.state, "identity", None)
    request_otp = getattr(resolver, "request_otp", None)
    if not callable(request_otp):
        raise HTTPException(status_code=400, detail="Chế độ đăng nhập Email OTP chưa bật (cần AUTH_MODE=otp)")
    try:
        return request_otp(body.email)
    except AuthError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.detail) from exc


@router.get("/auth/terms", response_model=TermsInfo)
def auth_terms() -> TermsInfo:
    """Điều khoản dữ liệu mà tài khoản mới phải đồng ý khi tự đăng ký (ADR-027)."""
    return TermsInfo(version=TERMS_VERSION, text=TERMS_TEXT)


@router.post("/auth/otp/verify", response_model=Identity)
def auth_otp_verify(body: OtpVerifyBody, request: Request, response: Response) -> Identity:
    """Xác thực OTP, tự tạo tài khoản nếu chưa có và cấp cookie phiên `gt_session`."""
    resolver = getattr(request.app.state, "identity", None)
    verify_otp = getattr(resolver, "verify_otp", None)
    issue_token = getattr(resolver, "issue_token", None)
    if not callable(verify_otp) or not callable(issue_token):
        raise HTTPException(status_code=400, detail="Chế độ đăng nhập Email OTP chưa bật (cần AUTH_MODE=otp)")
    try:
        identity = verify_otp(body.email, body.code, accept_terms=body.accept_terms)
    except AuthError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.detail) from exc
    token = issue_token(identity)
    ttl = getattr(resolver, "ttl_seconds", 7 * 24 * 3600)
    response.set_cookie(
        key="gt_session",
        value=token,
        max_age=ttl,
        httponly=True,
        samesite="lax",
        path="/",
    )
    return identity


@router.get("/auth/accounts", response_model=list[AccountSummary])
def auth_list_accounts(
    request: Request,
    identity: Identity = Depends(get_identity),
) -> list[AccountSummary]:
    """Danh sách tài khoản email đã đăng nhập (chỉ admin)."""
    if not identity.admin:
        raise HTTPException(status_code=403, detail="Chỉ admin mới xem được danh sách tài khoản")
    resolver = getattr(request.app.state, "identity", None)
    list_accounts = getattr(resolver, "list_accounts", None)
    if not callable(list_accounts):
        return []
    return list_accounts()


@router.patch("/auth/accounts/{email:path}", response_model=AccountSummary)
def auth_update_account_role(
    email: str,
    body: AccountRoleUpdateBody,
    request: Request,
    identity: Identity = Depends(get_identity),
) -> AccountSummary:
    """Admin phân quyền (Kỹ sư / Người duyệt / Admin) cho tài khoản email."""
    if not identity.admin:
        raise HTTPException(status_code=403, detail="Chỉ admin mới phân quyền được tài khoản")
    resolver = getattr(request.app.state, "identity", None)
    set_role = getattr(resolver, "set_account_role", None)
    if not callable(set_role):
        raise HTTPException(status_code=400, detail="Chế độ quản lý tài khoản Email OTP chưa bật")
    try:
        return set_role(email, body.role, body.admin)
    except AuthError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.detail) from exc


@router.post("/pipeline/ci", response_model=CiPipelineResponse)
def run_ci_pipeline(body: CiPipelineRequest, ci: CiPipeline = Depends(get_ci_pipeline)) -> CiPipelineResponse:
    """Chạy CI 3 stage đầu tuần tự: Static Check → Noise Check (Dev) → Jetson Check (logic ở `CiPipelineService`, dùng
    chung với tool `start_checkpoint_check` của agent)."""
    try:
        return ci.run(body)
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


class ModelNoteRequest(BaseModel):
    model_id: str
    note: str


@router.get("/pipeline/history")
def pipeline_history(
    model_id: str = Query(min_length=1),
    reader: StudioReader = Depends(get_studio_reader),
    ds_repo: DatasetRepository = Depends(get_dataset_repository),
    flow: FlowService = Depends(get_flow_service),
    desk: ReviewDesk = Depends(get_review_desk),
) -> dict:
    """Dòng thời gian, nguồn gốc dataset/train, checkpoint anh em cùng run và ghi chú kỹ thuật của một checkpoint."""
    detail = reader.get_model(model_id)
    if detail is None:
        raise HTTPException(status_code=404, detail=f"model '{model_id}' không tồn tại")

    m = detail.model
    ds = ds_repo.get_dataset(m.dataset_id) if m.dataset_id else None
    run_prefix = model_id.split("/")[0] if "/" in model_id else model_id

    all_models = reader.list_models()
    siblings = []
    for x in all_models:
        if x.id == model_id or x.id.startswith(f"{run_prefix}/"):
            ev = flow.shelf_evals(x.id, 0.8)
            dev_ev = [e for e in ev if e.split == "dev"]
            latest_dev = dev_ev[-1] if dev_ev else None
            siblings.append({
                "model_id": x.id,
                "val_loss": x.val_loss,
                "dev_passed": latest_dev.passed if latest_dev else None,
                "dev_supported": latest_dev.supported if latest_dev else None,
                "dev_rate": latest_dev.overall_rate if latest_dev else None,
                "dev_outcome": getattr(latest_dev, "outcome", None) if latest_dev else None,
            })

    events: list[dict] = []
    if ds is not None:
        events.append({
            "kind": "dataset",
            "title": f"Dataset gốc: {ds.id}",
            "detail": f"{ds.episodes} episodes · tác vụ {ds.task_id or '?'}",
            "at": getattr(ds, "created_at", None),
        })

    parent_model_id: str | None = None
    for j in reader.list_jobs():
        p = j.params or {}
        if j.type == "train" and p.get("run") == run_prefix:
            if isinstance(p.get("init_model_id"), str):
                parent_model_id = p["init_model_id"]
            events.append({
                "kind": "train",
                "title": f"Train Job #{j.id} ({j.status})",
                "detail": f"{p.get('model', m.model_type)} · {p.get('steps', '?')} steps · batch {p.get('batch_size', '?')}",
                "at": j.ended or j.created,
                "href": f"/jobs/{j.id}",
            })
        elif j.type in ("shelfeval", "simtest", "gate2") and (
            p.get("model_id") == model_id
            or (isinstance(p.get("models"), dict) and model_id in p["models"].values())
        ):
            events.append({
                "kind": j.type,
                "title": f"{j.type} Job #{j.id} ({j.status})",
                "detail": str(p.get("name") or j.name or ""),
                "at": j.ended or j.created,
                "href": f"/jobs/{j.id}",
            })

    for ev in flow.shelf_evals(model_id, 0.8):
        events.append({
            "kind": "eval_summary",
            "title": f"Noise Check ({ev.split} · {ev.benchmark})",
            "detail": f"{ev.passed}/{ev.supported} bộ thử đạt · outcome={getattr(ev, 'outcome', '?')}",
            "at": None,
        })

    for rev in desk.history(model_id):
        events.append({
            "kind": "review",
            "title": f"Duyệt: {rev.decision}",
            "detail": f"{rev.reviewer}{f' · {rev.reason}' if rev.reason else ''}",
            "at": rev.at,
        })

    # Ghi chú chỉ có ở ReviewDeskService thật: kiểm theo method public thay vì import src.services vào api (ADR-009).
    list_notes = getattr(desk, "notes", None)
    notes = list_notes(model_id) if callable(list_notes) else []
    for n in notes:
        events.append({
            "kind": "note",
            "title": f"Ghi chú ({n['author']})",
            "detail": n["note"],
            "at": n["at"],
        })

    return {
        "model_id": model_id,
        "model_type": m.model_type,
        "robot_id": m.robot_id,
        "dataset": {"id": ds.id, "episodes": ds.episodes, "task_id": ds.task_id} if ds else None,
        "parent_model_id": parent_model_id,
        "siblings": siblings,
        "events": events,
        "notes": notes,
    }


@router.post("/pipeline/notes")
def add_pipeline_note(
    body: ModelNoteRequest,
    identity: Identity = Depends(get_identity),
    desk: ReviewDesk = Depends(get_review_desk),
) -> dict:
    """Lưu ghi chú kỹ thuật cho checkpoint (Knowledge Retention)."""
    if not body.note.strip():
        raise HTTPException(status_code=400, detail="Nội dung ghi chú không được để trống")
    add_note = getattr(desk, "add_note", None)  # như trên: không import src.services (ADR-009)
    if not callable(add_note):
        raise HTTPException(status_code=501, detail="Store không hỗ trợ ghi chú")
    author = identity.email or "local"
    return add_note(body.model_id, author, body.note)

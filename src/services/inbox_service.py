"""Danh sách "Việc cần bạn" ở màn đầu (luật ở `src/models/inbox.py`): ghép từ job, hàng chờ duyệt và runner của người gọi.

Vì sao tồn tại: màn đầu cũ chỉ có lối vào Huấn luyện / Kiểm tra, không cho biết việc nào đang chờ mình; phải sang Tổng quan
hay Hàng chờ mới thấy job lỗi, kết quả mới hay checkpoint chờ duyệt.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from typing import Any

from src.models.auth import Identity
from src.models.inbox import Inbox, InboxItem, InboxStateRequest

JOB_LABEL = {
    "train": "Huấn luyện", "eval": "Đánh giá", "simtest": "Thử trong mô phỏng", "gate2": "Kiểm trên Jetson",
    "generate": "Sinh dữ liệu", "combine": "Gộp dataset", "validate": "Chấm validation", "rescore": "Chấm lại",
    "shelfeval": "Đánh giá bài kệ", "shelfbench": "Benchmark bài kệ", "export_bundle": "Xuất bundle",
    "deploy_build": "Đóng gói triển khai", "prepare_groot": "Chuẩn bị GR00T",
}
FAILED = {"failed", "interrupted"}
ACTIVE = {"queued", "running"}
ORDER = {"job_failed": 0, "review": 1, "stuck": 2, "runner_offline": 3, "running": 4}

# Cột của pipeline ở /workflow (`WorkflowBoard.tsx`): khoá bằng chứng → bước, theo thứ tự.
STEPS = (("static", "static"), ("noise_dev", "noise"), ("jetson", "jetson"), ("final", "final"))
STEP_LABEL = {"static": "Sẵn sàng đánh giá", "noise": "Đánh giá kịch bản", "jetson": "Jetson", "final": "Final"}
STATE_WORD = {"fail": "không đạt", "run": "đang chạy", "wait": "chờ chạy bước này", "ready": "chờ bước tiếp theo"}


def step_of(evidence: Any) -> tuple[str, str]:
    """(bước, tình trạng) của một checkpoint, cùng luật với `place()` ở `WorkflowBoard.tsx`: bước đầu tiên chưa đạt
    (Cảnh báo tính là qua); chưa đưa vào đánh giá thì ở Sẵn sàng đánh giá; Jetson / Final chưa chạy thì ở lại bước vừa
    qua. Qua cả bốn bước thì là ("review", "review")."""
    stages = {s.key: s for s in (getattr(evidence, "stages", None) or [])}
    entered = any(k != "static" and s.status not in ("missing", "not_required") for k, s in stages.items())
    last: tuple[str, str] | None = None
    for i, (key, step) in enumerate(STEPS):
        status = stages[key].status if key in stages else "missing"
        if i == 1 and not entered:
            return "static", "wait"
        if status == "not_required":
            continue
        if status in ("pass", "warn"):
            if i in (1, 2):
                last = (step, "ready")
            continue
        if status == "running":
            return step, "run"
        if status in ("fail", "stopped"):
            return step, "fail"
        if i in (2, 3) and last and status == "missing":
            return last
        return step, "wait"
    return "review", "review"


def _when(job: Any) -> str | None:
    return job.ended or job.started or job.created


def _age(ts: str | None, now: datetime) -> str:
    if not ts:
        return ""
    try:
        t = datetime.fromisoformat(ts.replace("Z", "")[:19])
    except ValueError:
        return ""
    minutes = int((now - t).total_seconds() // 60)
    if minutes < 1:
        return "vừa xong"
    if minutes < 60:
        return f"{minutes} phút trước"
    if minutes < 24 * 60:
        return f"{minutes // 60} giờ trước"
    return f"{minutes // (24 * 60)} ngày trước"


class InboxService:
    def __init__(self, access, reader, desk=None, runners=None, clock=datetime.now, evidence=None):
        self.access = access
        self.reader = reader
        self.desk = desk
        self.evidence = evidence  # ReviewEvidenceReader: checkpoint đang ở bước nào (None: mọi checkpoint chưa duyệt là chờ duyệt)
        self.runners = runners
        self.clock = clock

    def mark(self, identity: Identity, req: InboxStateRequest) -> None:
        self.access.set_inbox_state(identity, req.key, req.state)

    def inbox(self, identity: Identity, limit: int = 5) -> Inbox:
        now = self.clock()
        states = self.access.inbox_states(identity)
        items = self._job_items(identity, states, now) + self._review_items(identity) + self._runner_items(identity, now)
        items.sort(key=lambda i: (ORDER[i.kind], -(datetime.fromisoformat(i.at[:19]).timestamp() if i.at else 0)))
        return Inbox(items=items[: max(1, limit)], total=len(items))

    def _jobs(self, identity: Identity) -> list[Any]:
        jobs = self.reader.list_jobs()
        if not self.access.enforced(identity):
            return jobs  # chế độ dev: không biết ai, coi mọi job là của mình
        mine = self.access.owned_ids(identity, "job")
        return [j for j in jobs if str(j.id) in mine]

    def _job_items(self, identity: Identity, states: dict[str, str], now: datetime) -> list[InboxItem]:
        out: list[InboxItem] = []
        for j in self._jobs(identity):
            key = f"job:{j.id}"
            label = JOB_LABEL.get(j.type or "", j.type or "Job")
            title = f"{label} · {j.name}" if j.name else label
            status = j.status or ""
            if status in FAILED and states.get(key) != "dismissed":
                why = "bị ngắt giữa chừng" if status == "interrupted" else f"lỗi (mã {j.exit_code})" if j.exit_code else "lỗi"
                out.append(InboxItem(key=key, kind="job_failed", title=title, meta=f"{why} · {_age(_when(j), now)}",
                                     href=f"/jobs/{j.id}", action="Xem lỗi", at=_when(j), dismissible=True))
            elif status in ACTIVE:
                meta = "đang chờ máy GPU" if status == "queued" else f"đang chạy · bắt đầu {_age(j.started, now)}"
                out.append(InboxItem(key=key, kind="running", title=title, meta=meta, href=f"/jobs/{j.id}",
                                     action="Xem tiến độ", at=j.started or j.created))
        return out

    def _review_items(self, identity: Identity) -> list[InboxItem]:
        if self.desk is None:
            return []
        try:
            queue = [q for q in self.desk.queue() if q.latest is None]
        except Exception:  # DB chỉ mục chưa sẵn sàng: màn đầu vẫn hiện phần còn lại
            return []

        def place(q: Any) -> tuple[Any, str, str] | None:
            # Mỗi checkpoint đọc quyền và bằng chứng riêng (vài trăm ms): chạy song song để màn đầu không chờ lâu.
            if not self.access.can_review(identity, q.model_id):
                return None
            if self.evidence is None:
                return q, "review", "review"
            try:
                return (q, *step_of(self.evidence.evidence(q.model_id)))
            except Exception:
                return q, "static", "wait"

        with ThreadPoolExecutor(max_workers=8) as pool:
            placed = [p for p in pool.map(place, queue) if p is not None]
        out = [InboxItem(key=f"model:{q.model_id}", kind="review", title=f"Chờ bạn duyệt · {q.name or q.model_id}",
                         meta="đã qua đủ các bước, chờ quyết định", href=f"/review/{q.model_id}", action="Quyết định")
               for q, step, _ in placed if step == "review"]
        for _, step in STEPS:
            states = [state for _, st, state in placed if st == step]
            if not states:
                continue
            counts = [f"{states.count(k)} {w}" for k, w in STATE_WORD.items() if states.count(k)]
            out.append(InboxItem(key=f"step:{step}", kind="stuck", title=f"{len(states)} checkpoint dừng ở {STEP_LABEL[step]}",
                                 meta=" · ".join(counts), href=f"/workflow?stage={step}", action="Mở pipeline"))
        return out

    def _runner_items(self, identity: Identity, now: datetime) -> list[InboxItem]:
        if self.runners is None or not identity.email:
            return []
        try:
            runners = [r for r in self.runners.list_runners(identity) if r.owner_email == identity.email]
        except Exception:
            return []
        if not any(r.status == "offline" for r in runners):
            return []
        waiting = sum(1 for j in self._jobs(identity) if j.status == "queued")
        if not waiting:
            return []
        return [InboxItem(key=f"runner:{r.id}", kind="runner_offline", title=f"Runner {r.name} đang tắt",
                          meta=f"{waiting} job của bạn đang chờ máy GPU · thấy lần cuối {_age(r.last_seen_at, now)}",
                          href="/runners", action="Xem runner", at=r.last_seen_at)
                for r in runners if r.status == "offline"]

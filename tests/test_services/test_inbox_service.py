"""Danh sách "Việc cần bạn" (`src/services/inbox_service.py`, luật ở `src/models/inbox.py`)."""

from __future__ import annotations

from datetime import datetime
from types import SimpleNamespace as Row

import pytest

from src.models.auth import Identity
from src.models.inbox import InboxStateRequest
from src.models.training import JobSummary
from src.services.access_service import AccessService
from src.services.inbox_service import InboxService, step_of

NOW = datetime(2026, 12, 10, 12, 0, 0)
ALICE, BOB = "alice@lab.vn", "bob@lab.vn"


def who(email):
    return Identity(mode="otp", email=email, role="engineer")


def job(i, type_, status, at="2026-12-10T11:00:00", **kw):
    return JobSummary(id=i, type=type_, name=f"job{i}", status=status, created=at, started=at,
                      ended=None if status in ("queued", "running") else at, **kw)


class Reader:
    jobs = [
        job(1, "train", "failed", exit_code=1),
        job(2, "eval", "succeeded", at="2026-12-10T10:00:00"),
        job(3, "train", "running"),
        job(4, "combine", "succeeded"),  # job phụ: không thành "kết quả"
        job(5, "eval", "succeeded", at="2026-11-20T10:00:00"),  # quá 7 ngày
        job(6, "simtest", "failed"),  # của bob
        job(7, "train", "queued"),
    ]

    def list_jobs(self):
        return self.jobs


class Desk:
    def queue(self):
        return [Row(model_id="run_a/ckpt-1", name="ckpt-1", latest=None),
                Row(model_id="run_a/ckpt-2", name="ckpt-2", latest=object())]  # đã có quyết định


class Runners:
    def list_runners(self, identity):
        return [Row(id="r1", name="máy-lab", owner_email=ALICE, status="offline", last_seen_at="2026-12-10T09:00:00"),
                Row(id="r2", name="máy-bob", owner_email=BOB, status="offline", last_seen_at=None)]


@pytest.fixture
def svc(tmp_path):
    access = AccessService(tmp_path / "access.db")
    access.ensure_defaults(members={ALICE: "reviewer", BOB: "member"})
    for i in (1, 2, 3, 4, 5, 7):
        access.claim(who(ALICE), "job", str(i))
    access.claim(who(BOB), "job", "6")
    return InboxService(access, Reader(), desk=Desk(), runners=Runners(), clock=lambda: NOW)


def kinds(inbox):
    return [(i.kind, i.key) for i in inbox.items]


def test_only_my_work_in_priority_order(svc):
    box = svc.inbox(who(ALICE), limit=20)
    assert kinds(box) == [
        ("job_failed", "job:1"),
        ("review", "model:run_a/ckpt-1"),
        ("runner_offline", "runner:r1"),
        ("running", "job:3"),
        ("running", "job:7"),
    ]
    assert box.items[0].dismissible and box.items[0].meta.startswith("lỗi (mã 1)")
    assert "1 job của bạn đang chờ máy GPU" in box.items[2].meta


def test_limit_keeps_total(svc):
    box = svc.inbox(who(ALICE), limit=2)
    assert len(box.items) == 2 and box.total == 5


def test_finished_jobs_are_not_work(svc):
    keys = [k for _, k in kinds(svc.inbox(who(ALICE), limit=20))]
    assert not {"job:2", "job:4", "job:5"} & set(keys)  # đã xong: xem ở Hàng chờ


def test_dismiss_is_remembered_per_account(svc):
    svc.mark(who(ALICE), InboxStateRequest(key="job:1", state="dismissed"))
    svc.mark(who(ALICE), InboxStateRequest(key="job:1", state="seen"))  # không quay từ bỏ qua về đã xem
    assert "job:1" not in [k for _, k in kinds(svc.inbox(who(ALICE), limit=20))]
    assert "job:1" in [k for _, k in kinds(svc.inbox(Identity(mode="dev", role="engineer"), limit=20))]


def test_other_people_and_guests(svc):
    assert kinds(svc.inbox(who(BOB), limit=20)) == [("job_failed", "job:6")]  # bob không duyệt được, runner không bật job
    assert svc.inbox(who("guest@x.vn")).total == 0


def test_dev_mode_sees_every_job(svc):
    dev = Identity(mode="dev", role="engineer")
    keys = [k for _, k in kinds(svc.inbox(dev, limit=20))]
    assert {"job:1", "job:6", "job:3", "job:7"} <= set(keys)


# ---------------------------------------------------------------- checkpoint dừng ở bước nào (cùng luật với /workflow)



def ev(**status):
    keys = ("static", "noise_dev", "jetson", "final")
    return Row(stages=[Row(key=k, status=status.get(k, "missing")) for k in keys])


@pytest.mark.parametrize(("stages", "expected"), [
    ({}, ("static", "wait")),
    ({"static": "pass"}, ("static", "wait")),  # chưa đưa vào đánh giá kịch bản
    ({"static": "fail"}, ("static", "fail")),
    ({"static": "pass", "noise_dev": "running"}, ("noise", "run")),
    ({"static": "pass", "noise_dev": "fail"}, ("noise", "fail")),
    ({"static": "warn", "noise_dev": "pass"}, ("noise", "ready")),  # Jetson chưa chạy: ở lại bước vừa qua
    ({"static": "pass", "noise_dev": "warn", "jetson": "pass"}, ("jetson", "ready")),
    ({"static": "pass", "noise_dev": "pass", "jetson": "not_required"}, ("noise", "ready")),
    ({"static": "pass", "noise_dev": "pass", "jetson": "pass", "final": "fail"}, ("final", "fail")),
    ({"static": "pass", "noise_dev": "pass", "jetson": "pass", "final": "warn"}, ("review", "review")),
])
def test_step_of(stages, expected):
    assert step_of(ev(**stages)) == expected


class Evidence:
    by_model = {
        "m/1": ev(static="pass"),
        "m/2": ev(static="pass", noise_dev="fail"),
        "m/3": ev(static="pass", noise_dev="pass"),
        "m/4": ev(static="pass", noise_dev="running"),
        "m/5": ev(static="pass", noise_dev="pass", jetson="pass", final="pass"),
    }

    def evidence(self, model_id):
        return self.by_model[model_id]


class ManyDesk:
    def queue(self):
        return [Row(model_id=m, name=m, latest=None) for m in Evidence.by_model] + [
            Row(model_id="m/6", name="m/6", latest=object())]  # đã quyết định: không vào


def test_undecided_checkpoints_grouped_by_step(tmp_path):
    access = AccessService(tmp_path / "access.db")
    access.ensure_defaults(members={ALICE: "reviewer"})
    svc = InboxService(access, Reader(), desk=ManyDesk(), clock=lambda: NOW, evidence=Evidence())
    box = svc.inbox(who(ALICE), limit=20)
    review = [i for i in box.items if i.kind in ("review", "stuck")]
    assert [(i.kind, i.key, i.href) for i in review] == [
        ("review", "model:m/5", "/review/m/5"),
        ("stuck", "step:static", "/workflow?stage=static"),
        ("stuck", "step:noise", "/workflow?stage=noise"),
    ]
    assert review[2].title == "3 checkpoint dừng ở Đánh giá kịch bản"
    assert review[2].meta == "1 không đạt · 1 đang chạy · 1 chờ bước tiếp theo"

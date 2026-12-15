"""Người dùng phổ thông (ADR-027): điều khoản khi tự đăng ký, tự vào nhóm public, hạn mức GPU, đo GPU theo tài khoản."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pytest

from src.models.auth import TERMS_VERSION, AuthError
from src.models.training import QuotaExceededError
from src.services.access_service import AccessService
from src.services.otp_auth import OtpAccountsIdentity


def _auth(tmp_path: Path) -> tuple[OtpAccountsIdentity, list]:
    sent: list = []
    auth = OtpAccountsIdentity(db_path=tmp_path / "accounts.db", secret="test-secret-key",
                               sender=lambda email, code, ttl: sent.append((email, code, ttl)))
    return auth, sent


def _code(auth, sent, email: str) -> str:
    auth.request_otp(email)
    return sent[-1][1]


# ------------------------------------------------------------------ điều khoản
def test_new_account_needs_terms_and_code_is_not_burned(tmp_path):
    auth, sent = _auth(tmp_path)
    code = _code(auth, sent, "new@mail.com")
    with pytest.raises(AuthError) as err:
        auth.verify_otp("new@mail.com", code)
    assert err.value.status_code == 428 and "điều khoản" in err.value.detail
    ident = auth.verify_otp("new@mail.com", code, accept_terms=True)  # cùng mã vẫn dùng được
    assert ident.email == "new@mail.com"
    con = sqlite3.connect(tmp_path / "accounts.db")
    assert con.execute("SELECT version FROM account_terms WHERE email='new@mail.com'").fetchone()[0] == TERMS_VERSION


def test_existing_account_is_not_asked_again(tmp_path):
    auth, sent = _auth(tmp_path)
    auth.verify_otp("old@mail.com", _code(auth, sent, "old@mail.com"), accept_terms=True)
    assert auth.verify_otp("old@mail.com", _code(auth, sent, "old@mail.com")).email == "old@mail.com"


def test_new_account_hook_runs_once_and_failure_does_not_block_login(tmp_path):
    auth, sent = _auth(tmp_path)
    seen: list[str] = []
    auth.on_new_account = seen.append
    auth.verify_otp("a@mail.com", _code(auth, sent, "a@mail.com"), accept_terms=True)
    auth.verify_otp("a@mail.com", _code(auth, sent, "a@mail.com"))
    assert seen == ["a@mail.com"]

    def boom(_: str) -> None:
        raise RuntimeError("db down")

    auth.on_new_account = boom
    assert auth.verify_otp("b@mail.com", _code(auth, sent, "b@mail.com"), accept_terms=True).email == "b@mail.com"


# ------------------------------------------------------------------ nhóm public
def test_join_public_and_public_only(tmp_path):
    acc = AccessService(tmp_path / "access.db")
    acc.join_public("x@mail.com", "public")
    acc.join_public("x@mail.com", "public")  # lần hai không lỗi
    assert acc.public_only("x@mail.com", "public") is True
    acc.ensure_defaults(members={"x@mail.com": "member"})  # vào thêm nhóm lab → không còn bị hạn mức
    assert acc.public_only("x@mail.com", "public") is False
    assert acc.public_only("nobody@mail.com", "public") is False


# ------------------------------------------------------------------ đo GPU và hạn mức
class _Jobs:
    """Bảng job tối giản đủ cho `StudioJobs.gpu_usage` (cùng câu SQL, cùng cách lưu người bấm trong params._trace)."""

    def __init__(self, tmp_path: Path):
        from src.services.studio_jobs import StudioJobs

        self.db = tmp_path / "studio.db"
        con = sqlite3.connect(self.db)
        con.execute("CREATE TABLE job (id INTEGER PRIMARY KEY, type TEXT, name TEXT, status TEXT, command TEXT, params TEXT,"
                    " gpu INTEGER, pid INTEGER, log TEXT, created TEXT, started TEXT, ended TEXT, exit_code INTEGER,"
                    " result TEXT)")
        con.commit()
        con.close()

        class _Paths:
            def __init__(self, db):
                self.db = db

            def session(self):
                c = sqlite3.connect(self.db)
                c.row_factory = sqlite3.Row
                return c

        self.jobs = StudioJobs.__new__(StudioJobs)
        self.jobs.paths = _Paths(self.db)

    def add(self, actor, status, started=None, ended=None, gpu=1, created="2026-12-05T00:00:00", **extra):
        con = sqlite3.connect(self.db)
        con.execute("INSERT INTO job (type, status, params, gpu, created, started, ended) VALUES ('train',?,?,?,?,?,?)",
                    (status, json.dumps({"_trace": {"actor": actor}, **extra}), gpu, created, started, ended))
        con.commit()
        con.close()


def test_gpu_usage_counts_only_this_actor_gpu_jobs_this_month(tmp_path):
    j = _Jobs(tmp_path)
    j.add("u@mail.com", "done", "2026-12-05T10:00:00", "2026-12-05T11:30:00")  # 1,5 giờ
    j.add("u@mail.com", "queued")  # chưa chạy: chưa tính giờ, nhưng tính là đang xếp
    j.add("u@mail.com", "done", "2026-12-05T10:00:00", "2026-12-05T12:00:00", gpu=0)  # không dùng GPU
    j.add("other@mail.com", "done", "2026-12-05T10:00:00", "2026-12-05T20:00:00")
    j.add("u@mail.com", "done", "2026-11-20T10:00:00", "2026-11-20T20:00:00", created="2026-11-20T10:00:00")  # tháng trước
    used, active = j.jobs.gpu_usage("U@mail.com", "2026-12-01T00:00:00")
    assert used == 1.5 and active == 1


def test_quota_blocks_public_only_accounts(tmp_path, monkeypatch):
    from src.main import wire_public_users

    acc = AccessService(tmp_path / "access.db")
    acc.join_public("p@mail.com", "public")
    j = _Jobs(tmp_path)
    j.add("p@mail.com", "done", "2026-12-05T10:00:00", "2026-12-05T13:00:00")  # 3 giờ > hạn mức 2

    class _S:
        public_group, public_gpu_hours_per_month, public_max_active_jobs = "public", 2.0, 1

    class _State:
        access_guard, job_runner, identity = acc, j.jobs, None

    class _T:
        state = _State()

    monkeypatch.setattr("src.main._month_start", lambda: "2026-12-01T00:00:00")
    wire_public_users(_T(), _S())
    train = {"steps": 1000, "target": "runner"}
    with pytest.raises(QuotaExceededError, match="GPU-giờ"):
        j.jobs.quota_check("p@mail.com", train, "train")
    with pytest.raises(QuotaExceededError, match="chưa đo được"):  # loại job không đo được tiến độ: không chạy trên máy lab
        j.jobs.quota_check("p@mail.com", {"target": "runner"}, "gate2")
    j.jobs.quota_check("lab@mail.com", train, "train")  # không thuộc nhóm public: không hạn mức
    j.jobs.quota_check(None, train, "train")


def test_self_hosted_runner_and_colab_jobs_do_not_count(tmp_path):
    j = _Jobs(tmp_path)
    j.add("u@mail.com", "done", "2026-12-05T10:00:00", "2026-12-05T11:00:00")  # máy lab: 1 giờ
    j.add("u@mail.com", "done", "2026-12-05T10:00:00", "2026-12-05T20:00:00", assigned_runner_id="r-mine")
    j.add("u@mail.com", "running", "2026-12-05T10:00:00", None, target="colab")
    j.add("u@mail.com", "done", "2026-12-05T10:00:00", "2026-12-05T12:00:00", assigned_runner_id="r-lab")  # runner lab
    used, active = j.jobs.gpu_usage("u@mail.com", "2026-12-01T00:00:00", {"r-mine"})
    assert used == 3.0 and active == 0


def test_job_sent_to_own_runner_is_never_blocked(tmp_path, monkeypatch):
    from src.main import wire_public_users

    acc = AccessService(tmp_path / "access.db")
    acc.join_public("p@mail.com", "public")
    j = _Jobs(tmp_path)
    j.add("p@mail.com", "done", "2026-12-05T10:00:00", "2026-12-05T13:00:00")  # đã vượt hạn mức trên máy lab

    class _S:
        public_group, public_gpu_hours_per_month, public_max_active_jobs = "public", 2.0, 1

    class _Runners:
        def own_runner_ids(self, email):
            return {"r-mine"} if email == "p@mail.com" else set()

    class _State:
        access_guard, job_runner, identity, runner_service = acc, j.jobs, None, _Runners()

    class _T:
        state = _State()

    monkeypatch.setattr("src.main._month_start", lambda: "2026-12-01T00:00:00")
    wire_public_users(_T(), _S())
    j.jobs.quota_check("p@mail.com", {"runner_id": "r-mine"}, "gate2")  # máy của chính họ: không chặn, loại nào cũng được
    j.jobs.quota_check("p@mail.com", {"target": "colab"}, "train")
    with pytest.raises(QuotaExceededError, match="GPU runner trên máy của bạn"):
        j.jobs.quota_check("p@mail.com", {"steps": 1000, "target": "runner"}, "train")  # máy lab nhận: bị chặn

"""Token Hugging Face riêng của người dùng (`src/services/user_settings_service.py`, luật ở `src/models/user_settings.py`)."""

from __future__ import annotations

import sqlite3

import pytest
from cryptography.fernet import Fernet

from src.models.auth import Identity
from src.models.runner import RunnerClaimRequest, RunnerCreateRequest
from src.models.training import StudioActionError
from src.services.user_settings_service import UserSettingsService, fernet_key
from tests.test_services.test_runner_service import _insert_job, _make_services

TOKEN = "hf_abcDEF1234567890wxyz"
ALICE = Identity(mode="otp", email="alice@lab.vn", role="engineer")
BOB = Identity(mode="otp", email="bob@lab.vn", role="engineer")


@pytest.fixture
def svc(tmp_path):
    return UserSettingsService(tmp_path / "access.db", app_hf_token="hf_appTokenABCD", key=Fernet.generate_key())


def test_default_accounts_and_dev_mode_are_locked_to_the_app_token(svc):
    for who in (Identity(mode="otp", email="engineer", role="engineer"), Identity(mode="dev", role="engineer")):
        s = svc.settings(who).hf_token
        assert (s.source, s.last4, s.locked) == ("app", "ABCD", True) and s.locked_reason
        with pytest.raises(StudioActionError) as e:
            svc.set_hf_token(who, TOKEN)
        assert e.value.status_code == 403


def test_user_token_is_encrypted_and_never_returned(svc, tmp_path):
    assert svc.settings(ALICE).hf_token.source == "app"
    s = svc.set_hf_token(ALICE, TOKEN).hf_token
    assert (s.source, s.last4, s.locked) == ("user", "wxyz", False)
    assert TOKEN not in s.model_dump_json()
    stored = sqlite3.connect(tmp_path / "access.db").execute("SELECT ciphertext FROM user_secret").fetchone()[0]
    assert TOKEN not in stored  # lưu mã hóa
    assert svc.user_hf_token(ALICE.email) == TOKEN
    assert svc.user_hf_token("engineer") is None
    assert svc.clear_hf_token(ALICE).hf_token.source == "app" and svc.user_hf_token(ALICE.email) is None


def test_locked_without_app_token_says_so(tmp_path):
    svc = UserSettingsService(tmp_path / "a.db", key=Fernet.generate_key())
    s = svc.settings(Identity(mode="otp", email="reviewer", role="reviewer")).hf_token
    assert s.source == "none" and s.locked and "chưa đặt HF_TOKEN" in s.locked_reason


def test_no_key_means_no_saving(tmp_path):
    svc = UserSettingsService(tmp_path / "a.db", key=fernet_key(None, ""))
    assert svc.settings(ALICE).hf_token.source == "none"
    with pytest.raises(StudioActionError) as e:
        svc.set_hf_token(ALICE, TOKEN)
    assert e.value.status_code == 503


def test_a_changed_key_drops_the_old_token(tmp_path):
    UserSettingsService(tmp_path / "a.db", key=fernet_key(None, "secret-1")).set_hf_token(ALICE, TOKEN)
    assert UserSettingsService(tmp_path / "a.db", key=fernet_key(None, "secret-2")).user_hf_token(ALICE.email) is None


def test_only_the_owners_own_runner_receives_the_token(tmp_path, svc):
    jobs, runners = _make_services(tmp_path)
    runners.user_hf_token = svc.user_hf_token
    svc.set_hf_token(ALICE, TOKEN)
    alice_runner = runners.authenticate(runners.create_runner(ALICE, RunnerCreateRequest(name="alice-pc")).token)
    bob_runner = runners.authenticate(runners.create_runner(BOB, RunnerCreateRequest(name="bob-pc")).token)

    _insert_job(jobs, "train", {"owner_email": ALICE.email, "target": "runner"})
    claimed = runners.claim_job(alice_runner, RunnerClaimRequest()).job
    assert claimed is not None and claimed.hf_token == TOKEN
    with jobs.paths.session() as con:  # không lưu token vào job
        assert TOKEN not in con.execute("SELECT params FROM job WHERE id=?", (claimed.id,)).fetchone()[0]

    _insert_job(jobs, "train", {"owner_email": BOB.email, "target": "runner"})
    other = runners.claim_job(bob_runner, RunnerClaimRequest()).job
    assert other is not None and other.hf_token is None  # bob chưa đặt token: runner dùng token của nó


def test_a_shared_lab_runner_never_receives_a_users_token(tmp_path, svc):
    jobs, runners = _make_services(tmp_path)
    runners.user_hf_token = svc.user_hf_token
    svc.set_hf_token(ALICE, TOKEN)
    admin = Identity(mode="otp", email="admin@lab.vn", role="reviewer", admin=True)
    lab = runners.authenticate(runners.create_runner(admin, RunnerCreateRequest(name="lab-4090", visibility="lab")).token)
    _insert_job(jobs, "train", {"owner_email": ALICE.email, "target": "runner"})
    claimed = runners.claim_job(lab, RunnerClaimRequest()).job
    assert claimed is not None and claimed.hf_token is None  # máy của người khác: dùng token của runner

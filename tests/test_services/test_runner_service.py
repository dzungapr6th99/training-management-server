from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from src.api.deps import get_identity, get_runner_service
from src.main import app
from src.models.auth import Identity
from src.models.runner import (
    RunnerCapabilities,
    RunnerClaimRequest,
    RunnerCreateRequest,
    RunnerError,
    RunnerFinishRequest,
    RunnerHeartbeatRequest,
)
from src.services.auth_service import DevIdentity
from src.services.runner_service import RunnerService
from src.services.studio_db import SCHEMA, StudioPaths
from src.services.studio_indexer import StudioIndex
from src.services.studio_jobs import StudioJobs


def _make_services(tmp_path: Path) -> tuple[StudioJobs, RunnerService]:
    db = tmp_path / "studio.db"
    root = tmp_path / "studio"
    root.mkdir()
    assets = tmp_path / "assets"
    (assets / "design").mkdir(parents=True)
    con = sqlite3.connect(db)
    con.executescript(SCHEMA)
    con.commit()
    con.close()
    paths = StudioPaths(db=db, data_root=root, assets_root=assets)
    jobs = StudioJobs(paths, StudioIndex(paths))
    runners = RunnerService(jobs)
    return jobs, runners


def _insert_job(jobs: StudioJobs, job_type: str, params: dict, command: list[str] | None = None) -> int:
    with jobs.paths.session() as con:
        cur = con.execute(
            "INSERT INTO job (type, name, status, command, params, created) VALUES (?, ?, 'queued', ?, ?, '2026-12-09T00:00:00Z')",
            (job_type, f"{job_type}_1", json.dumps(command or ["echo", "ok"]), json.dumps(params)),
        )
        return int(cur.lastrowid)


def test_runner_ownership_and_visibility(tmp_path: Path) -> None:
    _, runners = _make_services(tmp_path)
    alice = Identity(mode="cloudflare", email="alice@lab.vn", role="engineer")
    bob = Identity(mode="cloudflare", email="bob@lab.vn", role="engineer")
    admin = Identity(mode="cloudflare", email="admin@lab.vn", role="reviewer", admin=True)

    with pytest.raises(RunnerError):
        runners.create_runner(alice, RunnerCreateRequest(name="shared", visibility="lab"))

    created = runners.create_runner(
        alice,
        RunnerCreateRequest(
            name="alice-4090",
            visibility="private",
            capabilities=RunnerCapabilities(gpu_name="RTX 4090", gpu_vram_gb=24.0),
        ),
    )
    assert created.token.startswith("gt_run_")
    assert len(runners.list_runners(alice)) == 1
    assert len(runners.list_runners(bob)) == 0
    assert len(runners.list_runners(admin)) == 1

    with pytest.raises(RunnerError):
        runners.revoke_runner(created.id, bob)

    runners.revoke_runner(created.id, alice)
    with pytest.raises(RunnerError):
        runners.authenticate(created.token)


def test_runner_claim_matches_owner_and_capabilities(tmp_path: Path) -> None:
    jobs, runners = _make_services(tmp_path)
    alice = Identity(mode="cloudflare", email="alice@lab.vn", role="engineer")
    bob = Identity(mode="cloudflare", email="bob@lab.vn", role="engineer")

    alice_runner = runners.create_runner(
        alice,
        RunnerCreateRequest(
            name="alice-train",
            visibility="private",
            capabilities=RunnerCapabilities(gpu_name="RTX 3060", gpu_vram_gb=12.0, has_isaac_sim=False),
        ),
    )
    auth_alice = runners.authenticate(alice_runner.token)

    # Job của Bob và job cần Isaac Sim không được claim bởi runner private/train của Alice
    _insert_job(jobs, "train", {"target": "runner", "owner_email": bob.email, "run": "r_bob"})
    _insert_job(jobs, "eval", {"target": "runner", "owner_email": alice.email, "requires_isaac_sim": True})
    _insert_job(jobs, "train", {"target": "runner", "owner_email": alice.email, "min_vram_gb": 24})
    ok_id = _insert_job(
        jobs,
        "train",
        {
            "target": "runner",
            "owner_email": alice.email,
            "min_vram_gb": 8,
            "run": "r_ok",
            "model": "act",
            "init": "scratch",
            "dataset": "ds_1",
            "steps": 100,
            "batch_size": 8,
        },
    )

    claimed = runners.claim_job(auth_alice, RunnerClaimRequest())
    assert claimed.job is not None
    assert claimed.job.id == ok_id

    # Lần claim tiếp theo không còn job phù hợp
    assert runners.claim_job(auth_alice, RunnerClaimRequest()).job is None

    # Heartbeat, log, finish
    hb = runners.heartbeat(auth_alice, RunnerHeartbeatRequest(current_job_id=ok_id))
    assert hb.status == "busy"
    runners.append_log(auth_alice, ok_id, "step 1 loss=0.42\n")
    runners.finish_job(
        auth_alice,
        ok_id,
        RunnerFinishRequest(status="succeeded", exit_code=0, wall_seconds=1.5, result={"hf_revision": "abc123"}),
    )

    with jobs.paths.session() as con:
        row = con.execute("SELECT status, exit_code, result FROM job WHERE id=?", (ok_id,)).fetchone()
        assert row["status"] == "succeeded"
        assert row["exit_code"] == 0
        assert "abc123" in row["result"]


def test_runner_api_routes(tmp_path: Path) -> None:
    _, runners = _make_services(tmp_path)
    dev_id = Identity(mode="otp", email="long@lab.vn", role="engineer")
    prev_identity = getattr(app.state, "identity", None)
    app.state.identity = DevIdentity()
    app.dependency_overrides[get_runner_service] = lambda: runners
    app.dependency_overrides[get_identity] = lambda: dev_id
    try:
        client = TestClient(app)

        resp = client.post("/api/runners", json={"name": "mac-dev", "visibility": "private"})
        assert resp.status_code == 201
        token = resp.json()["token"]
        runner_id = resp.json()["id"]

        listed = client.get("/api/runners")
        assert listed.status_code == 200
        assert any(r["id"] == runner_id for r in listed.json())

        # Không có token -> 401
        assert client.post("/api/runners/claim", json={}).status_code == 401

        # Có token -> tải được script runner và claim rỗng
        assert client.get("/api/runners/script").status_code == 401
        script_resp = client.get("/api/runners/script", headers={"Authorization": f"Bearer {token}"})
        assert script_resp.status_code == 200
        assert "GraspTransfer GPU Runner" in script_resp.text
        hf_resp = client.get("/api/runners/hf-sync", headers={"Authorization": f"Bearer {token}"})
        assert hf_resp.status_code == 200
        assert "upload_artifact" in hf_resp.text

        claim = client.post("/api/runners/claim", json={}, headers={"Authorization": f"Bearer {token}"})
        assert claim.status_code == 200
        assert claim.json()["job"] is None

        # Thu hồi -> token cũ bị 401
        assert client.delete(f"/api/runners/{runner_id}").status_code == 204
        assert client.post("/api/runners/claim", json={}, headers={"Authorization": f"Bearer {token}"}).status_code == 401
    finally:
        app.dependency_overrides.clear()
        app.state.identity = prev_identity


def test_gpu_runner_build_train_and_cleanup(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import scripts.gpu_runner as gr
    from src.services.hf_sync import HfArtifactRef

    ds_dir = tmp_path / "datasets" / "ds_shelf"
    ds_dir.mkdir(parents=True)
    argv, out_dir = gr.build_train_argv(
        {"run": "run_01", "dataset": "ds_shelf", "model": "act", "steps": 200, "batch_size": 16, "lr": 1e-4},
        tmp_path,
        {"gpu_count": 1},
        dataset_dir=ds_dir,
    )
    assert "lerobot.scripts.lerobot_train" in argv
    assert "--policy.type=act" in argv
    assert "--policy.device=cuda" in argv
    assert f"--dataset.root={ds_dir}" in argv
    assert f"--output_dir={out_dir}" in argv
    assert "--policy.optimizer_lr=0.0001" in argv

    # Tạo checkpoint giả + thư mục init tạm
    (out_dir / "checkpoints" / "000200").mkdir(parents=True)
    (out_dir / "checkpoints" / "000200" / "model.safetensors").write_bytes(b"weights")
    init_tmp = tmp_path / "init_models" / "parent"
    init_tmp.mkdir(parents=True)

    # Nếu upload lỗi -> KHÔNG xóa out_dir để tránh mất checkpoint
    def _fail_upload(*_a, **_kw):
        raise RuntimeError("network down")

    monkeypatch.setattr("src.services.hf_sync.upload_artifact", _fail_upload)
    with pytest.raises(RuntimeError, match="network down"):
        gr._upload_and_cleanup(out_dir, {"run": "run_01"}, tmp_path, "hf_tok", default_repo="org/repo", cleanup_dirs=[init_tmp])
    assert out_dir.exists()
    assert init_tmp.exists()

    # Upload thành công -> tự dọn out_dir và init_tmp
    monkeypatch.setattr(
        "src.services.hf_sync.upload_artifact",
        lambda *_a, **_kw: HfArtifactRef(repo_id="org/repo", revision="rev123", repo_type="model"),
    )
    res, logs = gr._upload_and_cleanup(
        out_dir, {"run": "run_01"}, tmp_path, "hf_tok", default_repo="org/repo", cleanup_dirs=[init_tmp]
    )
    assert res == {"hf_repo": "org/repo", "hf_revision": "rev123", "hf_repo_type": "model", "cleaned_up": True}
    assert not out_dir.exists()
    assert not init_tmp.exists()
    assert any("rev123" in line for line in logs)


def test_gpu_runner_vram_preflight_blocks_low_vram() -> None:
    import scripts.gpu_runner as gr

    ok, err, meta = gr.check_vram_preflight(
        "train",
        {"model": "smolvla"},
        {"gpu_count": 1, "gpu_vram_gb": 12.0, "gpu_vram_free_gb": 3.2},
    )
    assert ok is False
    assert err is not None and "Không đủ VRAM trống" in err
    assert meta["stage"] == "vram_preflight"
    assert meta["vram_required_gb"] == 8.0

    ok2, err2, _ = gr.check_vram_preflight(
        "train",
        {"model": "act"},
        {"gpu_count": 1, "gpu_vram_gb": 12.0, "gpu_vram_free_gb": 9.5},
    )
    assert ok2 is True
    assert err2 is None

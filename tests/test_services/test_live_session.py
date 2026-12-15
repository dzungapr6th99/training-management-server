"""Phiên chạy thử trực tiếp (ADR-028): luật mở phiên, tunnel runner ↔ trình duyệt qua WebSocket thật (TestClient)."""

from __future__ import annotations

import json
import threading
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from src.api.live_routes import router
from src.models.auth import Identity
from src.models.live import LiveSessionInfo, LiveSessionRequest
from src.models.training import StudioConflictError, StudioInvalidError
from src.services.live_hub import LiveHub
from src.services.live_session_service import LiveSessionService

COMMIT = "6d6fe3b88774b455091f4699062efc43ab94c281"
MID = "franka_shelf_turbovla_2026_12_10_stage2/020000"


# ------------------------------------------------------------------ luật mở phiên
class Jobs:
    def __init__(self):
        self.submitted = []
        self.paths = SimpleNamespace(session=self._session)
        self.active = None

    def _session(self):
        jobs = self

        class Con:
            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

            def execute(self, sql, args=()):
                rows = [{"id": 7}] if jobs.active and "live_session" in sql else []
                return SimpleNamespace(fetchone=lambda: rows[0] if rows else None, fetchall=lambda: rows)

        return Con()

    def submit(self, jtype, name, cmd, params, gpu=True):
        self.submitted.append((jtype, params, gpu))
        return 42


def model(path=f"hf:org/grounded@{COMMIT}", kind="turbovla"):
    return SimpleNamespace(model=SimpleNamespace(id=MID, path=path, model_type=kind, robot_id="franka_fr3"))


def service(decision="approve", task="shelfpicking_local_data", m=None, jobs=None):
    jobs = jobs or Jobs()
    repo = SimpleNamespace(get_model=lambda mid: m or model())
    dec = SimpleNamespace(decision=decision) if decision else None
    return LiveSessionService(jobs, repo, latest_decision=lambda mid: dec, task_of=lambda m: task), jobs


ME = Identity(mode="dev", role="reviewer", email="long@lab.vn")


def test_approved_shelf_checkpoint_from_hf_becomes_a_runner_job():
    svc, jobs = service()
    assert svc.start(ME, LiveSessionRequest(model_id=MID, max_minutes=15)) == 42
    jtype, p, gpu = jobs.submitted[0]
    assert jtype == "live_session" and gpu
    assert p["target"] == "runner" and p["requires_isaac_sim"] and p["owner_email"] == "long@lab.vn"
    assert (p["hf_repo"], p["hf_commit"], p["step"], p["max_minutes"]) == ("org/grounded", COMMIT, "020000", 15)


@pytest.mark.parametrize("kw,err", [
    ({"decision": "reject"}, StudioConflictError),
    ({"decision": None}, StudioConflictError),
    ({"task": "shop2"}, StudioInvalidError),
    ({"m": model(path="outputs/run/checkpoints/020000/pretrained_model")}, StudioInvalidError),
    ({"m": model(kind="groot")}, StudioInvalidError),
])
def test_only_approved_shelf_checkpoints_on_hf(kw, err):
    svc, jobs = service(**kw)
    with pytest.raises(err):
        svc.start(ME, LiveSessionRequest(model_id=MID))
    assert jobs.submitted == []


def test_one_session_per_checkpoint():
    jobs = Jobs()
    jobs.active = True
    svc, _ = service(jobs=jobs)
    with pytest.raises(StudioConflictError):
        svc.start(ME, LiveSessionRequest(model_id=MID))


# ------------------------------------------------------------------ tunnel qua WebSocket
class FakeSessions:
    def __init__(self):
        self.stopped = []

    def runner_owns(self, job_id, token):
        return job_id == 5 and token == "rtok"

    def info(self, job_id):
        return LiveSessionInfo(job_id=job_id, model_id=MID, job_status="running", connected=False) if job_id == 5 else None

    def stop(self, job_id):
        self.stopped.append(job_id)


@pytest.fixture
def app():
    a = FastAPI()
    a.include_router(router, prefix="/api")
    a.state.live_hub = LiveHub()
    a.state.live_sessions = FakeSessions()
    return a


def runner_loop(ws, seen):
    """Runner giả: báo sẵn sàng, gửi một ảnh, trả lời mọi yêu cầu bằng đường và thân nhận được, dừng khi nhận stop."""
    ws.send_text(json.dumps({"type": "phase", "text": "Mở Isaac Sim"}))
    ws.send_bytes(b"F" + b"\xff\xd8JPEG\xff\xd9")
    ws.send_text(json.dumps({"type": "ready"}))
    while True:
        m = json.loads(ws.receive_text())
        seen.append(m)
        if m["type"] == "stop":
            return
        ws.send_text(json.dumps({"type": "res", "id": m["id"], "status": 200,
                                 "body": {"path": m["path"], "query": m["query"], "body": m["body"]}}))


def test_tunnel_rejects_wrong_token(app):
    c = TestClient(app)
    with pytest.raises(Exception), c.websocket_connect("/api/live/5/tunnel", headers={"Authorization": "Bearer x"}) as ws:
        ws.receive_text()


def test_browser_reaches_the_session_through_the_runner(app):
    seen: list = []
    with TestClient(app) as c, c.websocket_connect("/api/live/5/tunnel", headers={"Authorization": "Bearer rtok"}) as ws:
        t = threading.Thread(target=runner_loop, args=(ws, seen), daemon=True)
        t.start()
        for _ in range(200):  # chờ runner báo sẵn sàng
            info = c.get("/api/live/5").json()
            if info["connected"]:
                break
            threading.Event().wait(0.01)
        assert info["connected"] and info["phase"] == "Mở Isaac Sim" and info["cameras"] == ["front"]
        r = c.post("/api/live/5/api/orders", json={"text": "bữa sáng"})
        assert r.status_code == 200 and r.json() == {"path": "/api/orders", "query": "", "body": {"text": "bữa sáng"}}
        r = c.get("/api/live/5/api/events?after=3")
        assert r.json()["query"] == "after=3"
        assert c.get("/api/live/5/api/executor").status_code == 404  # không đổi được người gắp
        assert c.post("/api/live/5/api/models").status_code == 404
        img = c.get("/api/live/5/camera/front.jpg")
        assert img.status_code == 200 and img.content.startswith(b"\xff\xd8")
        assert c.get("/api/live/5/camera/wrist.jpg").status_code == 404
        assert c.post("/api/live/5/stop").status_code == 204
        t.join(timeout=5)
    assert seen[-1] == {"type": "stop"} and app.state.live_sessions.stopped == [5]


def test_requests_wait_for_a_ready_session(app):
    c = TestClient(app)
    r = c.get("/api/live/5/api/state")
    assert r.status_code == 503
    assert c.get("/api/live/9").status_code == 404


# ------------------------------------------------------------------ runner
def test_only_runners_with_isaac_jetson_and_live_config_take_live_jobs():
    from src.services.runner_service import _job_matches_runner

    job = {"type": "live_session", "params": json.dumps({"target": "runner", "owner_email": "long@lab.vn"})}
    lab = {"id": "r1", "visibility": "lab", "owner_email": "x@lab.vn"}
    full = {"has_isaac_sim": True, "jetson_ssh": ["orin32"], "live_session": True}
    assert _job_matches_runner(job, lab, full)
    assert not _job_matches_runner(job, lab, {**full, "live_session": False})
    assert not _job_matches_runner(job, lab, {**full, "jetson_ssh": []})
    assert not _job_matches_runner(job, lab, {**full, "has_isaac_sim": False})


def test_runner_argv_carries_the_job_but_never_the_token(tmp_path):
    import scripts.gpu_runner as gr

    script = tmp_path / "shelf_task_session.py"
    isaac = tmp_path / "python.sh"
    script.write_text("", encoding="utf-8")
    isaac.write_text("", encoding="utf-8")
    cfg = {"live": {"isaac_python": str(isaac), "session_script": str(script), "sim_scripts": str(tmp_path),
                    "train_python": "py", "agent_url": "http://orin:8080/api/vla"}}
    live = gr.live_config(cfg)
    assert live and gr.live_config({"live": {**cfg["live"], "agent_url": ""}}) is None
    params = {"hf_repo": "org/g", "hf_commit": COMMIT, "model_id": MID, "model_type": "turbovla",
              "agent_profile": "franka_shelf_turbovla_2026_12_10_stage2", "bundle_version": "web-20261213-211543",
              "max_minutes": 15}
    argv = gr.build_live_argv("https://app", 9, params, live, {"ssh": "jetson@orin", "key": "~/.ssh/k"}, tmp_path)
    s = " ".join(argv)
    assert "--profile franka_shelf_turbovla_2026_12_10_stage2" in s and "--bundle-version web-20261213-211543" in s
    assert "--jetson jetson@orin" in s and "--max-minutes 15" in s and "--job-id 9" in s
    assert "token" not in s.lower()

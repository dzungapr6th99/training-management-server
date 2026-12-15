"""Spec 004: chạy lại scenario X / B của bộ fault injection qua API sản phẩm thật (TestClient), assert kết quả đã chốt.

Fixture dựng bằng chính builder của `cases/adversarial` và `cases/input_robustness` (không định nghĩa lại scenario), trong
thư mục riêng dưới `data/fault-injection/` rồi xóa sau test. Không patch validator; chỉ thay launcher job bằng no-op (không
chạy worker / GPU / sim).
"""

from __future__ import annotations

import gc
import shutil
import sqlite3
import sys
import uuid
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from src.services.studio_db import StudioPaths
from tests.fault_injection.cases import adversarial, input_robustness
from tests.fault_injection.common import ROOT, make_app

# case → {check: trạng thái mong đợi}; `passed` = không có check fail
EXPECTED = {
    "G01": {},  # đối chứng: như dev
    "X01": {"image_resolution": "fail"},
    "X03": {"dataset_stats": "fail"},
    "X04": {"state_variance": "fail"},
    "X05": {"state_variance": "fail"},
    "X06": {"state_variance": "fail"},
    "X07": {"state_variance": "fail"},
    "X08": {"state_variance": "fail"},
    "X09": {"state_variance": "fail"},
    "X10": {"dataset_stats": "fail", "joint_convention": "fail"},
    "X11": {"dataset_stats": "fail", "joint_convention": "fail"},
    "X12": {"joint_convention": "fail"},
    "B01": {"dataset_stats": "fail", "joint_convention": "fail"},
    "B02": {"dataset_stats": "fail", "joint_convention": "fail"},
    "B03": {"joint_convention": "fail"},
    "B04": {"joint_convention": "fail"},
    "B05": {"state_variance": "fail"},
    "B06": {"state_variance": "fail"},
}


def _client(builder, base: Path):
    paths = builder.build(base)
    scripts = base / "eval-scripts"
    scripts.mkdir()
    for name in ("dual_orca_pick_sim.py", "policy_server.py"):
        (scripts / name).write_text("# test placeholder, never executed\n", encoding="utf-8")
    configured = StudioPaths(db=paths.db, data_root=paths.data_root, assets_root=paths.assets_root,
                             train_python=Path(sys.executable))
    app = make_app(configured, base / "review.db", isaac=Path(sys.executable), scripts=scripts)
    app.state.job_runner.ensure_started = lambda: None  # job ở lại hàng chờ, không chạy tiến trình
    return TestClient(app, raise_server_exceptions=False), paths, app


@pytest.fixture(scope="module")
def clients():
    base = ROOT / "data" / "fault-injection" / f"pytest-004-{uuid.uuid4().hex[:8]}"
    built = []
    try:
        built.append(_client(adversarial, base / "adversarial"))
        built.append(_client(input_robustness, base / "robustness"))
        adv, rob = ((c, paths) for c, paths, _ in built)
        yield {"X": adv, "G": adv, "B": rob}
    finally:
        for client, _, app in built:
            client.close()
            app.state.job_runner.stop()
        del built
        gc.collect()  # Windows: kết nối sqlite chưa thu gom giữ khóa file DB
        shutil.rmtree(base)


def _gate1(clients, case_id):
    client, _ = clients[case_id[0]]
    r = client.get("/api/gate1", params={"model_id": f"fixture_{case_id}/000001"})
    return r


@pytest.mark.parametrize("case_id", sorted(EXPECTED))
def test_gate1_scenarios_return_structured_result(clients, case_id):
    r = _gate1(clients, case_id)
    assert r.status_code == 200, r.text  # B01–B05: không còn HTTP 500
    body = r.json()
    status = {c["name"]: c["status"] for c in body["checks"]}
    for name, expected in EXPECTED[case_id].items():
        assert status[name] == expected, (name, body["checks"])
        reason = next(c["reason"] for c in body["checks"] if c["name"] == name)
        assert reason and "Traceback" not in reason
    assert body["passed"] is (not any(s == "fail" for s in status.values()))
    if EXPECTED[case_id]:
        assert body["passed"] is False


def test_control_g01_keeps_dev_result(clients):
    body = _gate1(clients, "G01").json()
    assert body["passed"] is True
    status = {c["name"]: c["status"] for c in body["checks"]}
    assert status["dataset_stats"] == "pass" and status["state_variance"] == "pass"
    assert status["image_resolution"] == "pass"  # fixture: checkpoint và dataset cùng 256×256


def test_x02_states_gripper_convention_without_inventing_metadata(clients):
    body = _gate1(clients, "X02").json()
    joint = next(c for c in body["checks"] if c["name"] == "joint_convention")
    assert joint["status"] in ("pass", "warn") and "0 mở, 1 nắm" in joint["reason"]
    assert "chưa có metadata" in joint["reason"] and "gripper_semantics" not in joint["reason"]


def test_b03_b04_report_unreadable_embodiment(clients):
    for cid in ("B03", "B04"):
        joint = next(c for c in _gate1(clients, cid).json()["checks"] if c["name"] == "joint_convention")
        assert "không đọc được" in joint["reason"] and "not-a-number" in joint["reason"]


def _eval_jobs(db: Path) -> int:
    with sqlite3.connect(db) as con:
        return con.execute("SELECT COUNT(*) FROM job WHERE type='eval'").fetchone()[0]


def test_x12_eval_rejected_when_gate1_fails_and_control_accepted(clients):
    client, paths = clients["X"]
    before = _eval_jobs(paths.db)
    bad = client.post("/api/jobs/eval", json={"model_id": "fixture_X12/000001", "task_id": "dual_orca_pick"})
    assert bad.status_code == 400 and "kiểm tra tĩnh" in bad.json()["detail"] and "joint_convention" in bad.json()["detail"]
    assert _eval_jobs(paths.db) == before
    good = client.post("/api/jobs/eval", json={"model_id": "fixture_G01/000001", "task_id": "dual_orca_pick"})
    assert good.status_code == 200, good.text
    assert _eval_jobs(paths.db) == before + 1


def test_demo_finds_frontend_eval_submit_screen_when_it_exists(tmp_path):
    """X12 demo mở màn gửi eval khi frontend có màn đó; chưa có thì None (demo dùng màn Review + tab JSON)."""
    from tests.fault_injection.demo import eval_submit_route

    app = tmp_path / "src" / "app"
    screen = app / "evals" / "protocols" / "[task]"
    screen.mkdir(parents=True)
    (screen / "page.tsx").write_text("export default function Page() { return null; }", encoding="utf-8")
    assert eval_submit_route(app) is None
    (screen / "EvalJobForm.tsx").write_text('await api.POST("/api/jobs/eval", { body });', encoding="utf-8")
    assert eval_submit_route(app) == "/evals/protocols/dual_orca_pick"

"""Route đánh giá theo protocol (spec 003, contracts/api.md) trên cây dữ liệu mẫu; không chạy sim / GPU."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from src.api.eval_routes import router as eval_router
from src.main import wire_eval, wire_training
from src.models.review import Gate1Check, Gate1Result
from src.services.eval_protocol import load_protocol
from src.services.eval_service import DEMO_SIM_DIR
from src.services.studio_indexer import StudioIndex
from tests.studio_sample import make_db, make_sample_tree

DEMO_SIM = DEMO_SIM_DIR / "humanoid_pallet_sim_evalproto.py"


@pytest.fixture
def env(tmp_path):
    tree = make_sample_tree(tmp_path / "sample")
    db = make_db(tmp_path / "studio.db")
    py = tmp_path / "env" / "python"
    py.parent.mkdir()
    py.write_text("")
    paths = tree.paths(db, train_python=py)
    StudioIndex(paths).reindex()
    scripts = tmp_path / "scripts"
    scripts.mkdir()
    for f in ("dual_orca_pick_sim.py", "policy_server.py"):  # sim demo pallet nằm ở src/services/sim
        (scripts / f).write_text("")
    isaac = tmp_path / "isaac" / "python.bat"
    isaac.parent.mkdir()
    isaac.write_text("")
    app = FastAPI()
    wire_training(app, paths)
    wire_eval(app, paths, isaac_python=isaac, scripts_dir=scripts)
    app.include_router(eval_router, prefix="/api")
    app.state.job_runner.ensure_started = lambda: None  # không chạy worker: job ở lại hàng chờ
    return TestClient(app), app, paths


def a_model(client_app) -> str:
    _, app, _ = client_app
    return app.state.studio_reader.list_models()[0].id


class _PassedGate1:
    """Cổng 1 đạt. Model mẫu lệch camera với robot nên fail cổng 1 thật; test luồng gửi job thay cả hai kiểm khớp robot
    (`_check_model_fits_task` và cổng 1). Cổng 1 thật chặn eval có test riêng (spec 004, X12)."""

    def check(self, model_id):
        return Gate1Result(model_id=model_id, ran_at="t", passed=True, checks=[], checker="test")


def bypass_robot_checks(app) -> None:
    app.state.eval_service._check_model_fits_task = lambda m, t: None
    app.state.eval_service.gate1 = _PassedGate1()


# ------------------------------------------------------------------------------------------------ protocol
def test_list_and_detail(env):
    c, _, _ = env
    r = c.get("/api/eval-protocols")
    assert r.status_code == 200 and {p["task_id"] for p in r.json()} == {"humanoid_pallet", "dual_orca_pick"}
    d = c.get("/api/eval-protocols/humanoid_pallet").json()
    cam = next(f for f in d["factors"] if f["factor"]["name"] == "camera_pose")
    assert cam["band"]["ood"] == [[0.8, 1.0]] and cam["supported"] is True
    assert {i["code"] for i in d["issues"]} >= {"data_overlap_ood", "proxy_not_trained"} and d["valid"]
    assert len(d["suites"]) == 36
    assert c.get("/api/eval-protocols/cube_in_box").status_code == 404


def test_detail_for_model_and_unknown_model(env):
    c, _, _ = env
    d = c.get("/api/eval-protocols/humanoid_pallet", params={"model_id": a_model(env)}).json()
    assert d["uses_language"] is True  # model mẫu là SmolVLA
    assert c.get("/api/eval-protocols/humanoid_pallet", params={"model_id": "nope"}).status_code == 404


def test_act_model_skips_language(env):
    _, app, _ = env
    svc = app.state.eval_service
    act = type("M", (), {"model_type": "act"})()
    assert svc._uses_language(act) is False
    svc._model = lambda mid: act
    skipped = [s for s in svc.protocol_detail("humanoid_pallet", "x").suites if s.skipped_reason]
    assert {s.name for s in skipped} == {"lang_heldout", "lang_empty", "lang_vi"}


def test_estimate(env):
    c, _, _ = env
    e = c.get("/api/eval-protocols/humanoid_pallet/estimate",
              params={"confirm_suites": ["ood_camera_pose", "ood_part_mass"]}).json()
    assert e["levels"]["screening"]["suites"] == 36 and e["levels"]["screening"]["within_budget"]
    assert e["levels"]["confirm"]["suites"] == 3 and e["levels"]["confirm"]["episodes"] == 243
    assert "người duyệt" in e["why_levels"] and "đã đo" in e["basis"] and "60 s / episode" in e["basis"]
    assert c.get("/api/eval-protocols/humanoid_pallet/estimate", params={"confirm_suites": ["x"]}).status_code == 400


# ------------------------------------------------------------------------------------------------ gửi job
def test_submit_rejects_before_queue(env):
    c, app, _ = env
    mid = a_model(env)
    r = c.post("/api/jobs/eval", json={"model_id": mid, "task_id": "humanoid_pallet"})
    assert r.status_code == 400 and "không khớp robot" in r.json()["detail"]  # model mẫu 2 camera ≠ robot 3 camera
    assert c.post("/api/jobs/eval", json={"model_id": "nope", "task_id": "humanoid_pallet"}).status_code == 404
    assert c.post("/api/jobs/eval", json={"model_id": mid, "task_id": "nope"}).status_code == 404
    app.state.eval_service._check_model_fits_task = lambda m, t: None
    r = c.post("/api/jobs/eval", json={"model_id": mid, "task_id": "humanoid_pallet", "level": "confirm"})
    assert r.status_code == 400 and "ít nhất một suite" in r.json()["detail"]
    app.state.eval_service.isaac_python = None
    r = c.post("/api/jobs/eval", json={"model_id": mid, "task_id": "humanoid_pallet"})
    assert r.status_code == 400 and "STUDIO_ISAAC_PYTHON" in r.json()["detail"]


def test_submit_queues_eval_job_and_writes_plan(env):
    c, app, paths = env
    mid = a_model(env)
    bypass_robot_checks(app)
    r = c.post("/api/jobs/eval", json={"model_id": mid, "task_id": "humanoid_pallet"})
    assert r.status_code == 200, r.text
    rid = r.json()["report_id"]
    plan = json.loads((paths.results / "evalproto" / rid / "plan.json").read_text(encoding="utf-8"))
    assert plan["level"] == "screening" and len(plan["suites"]) == 36 and plan["sim_kind"] == "demo"
    assert plan["perturb_arg"] == "--perturb-json" and Path(plan["sim_cmd"][-1]) == DEMO_SIM
    assert plan["env"]["STUDIO_SIM_SCRIPTS_DIR"].endswith("scripts")
    assert plan["env"]["STUDIO_DESIGN_DIR"] and "HF_HOME" in plan["env"]
    with paths.session() as con:
        job = dict(con.execute("SELECT * FROM job WHERE id=?", (r.json()["id"],)).fetchone())
    assert job["type"] == "eval" and job["status"] == "queued" and job["gpu"] == 1
    assert json.loads(job["command"])[-1].endswith("plan.json")
    dup = c.post("/api/jobs/eval", json={"model_id": mid, "task_id": "humanoid_pallet"})
    assert dup.status_code == 409


def test_over_budget_rejected(env):
    c, app, _ = env
    app.state.eval_service._check_model_fits_task = lambda m, t: None
    app.state.eval_service.budget_hours = 1.0
    r = c.post("/api/jobs/eval", json={"model_id": a_model(env), "task_id": "humanoid_pallet"})
    assert r.status_code == 400 and "vượt ngân sách" in r.json()["detail"]


# ------------------------------------------------------------------------------------------------ báo cáo
def _write_report(paths, rid="humanoid_pallet_m_1"):
    p = load_protocol("humanoid_pallet")
    d = paths.results / "evalproto" / rid
    (d / "suites").mkdir(parents=True)
    rows = [("nominal", "nominal", 18), ("ood_camera_pose", "ood", 9), ("ood_part_mass", "ood", 12)]
    plan = {"report_id": rid, "task_id": p.task_id, "protocol_version": p.version, "protocol": p.model_dump(),
            "model_id": "m", "policy_type": "smolvla", "uses_language": True, "level": "screening",
            "sim_kind": "demo", "min_conclusive": 81, "suites": [{"name": n, "kind": k} for n, k, _ in rows]}
    (d / "plan.json").write_text(json.dumps(plan), encoding="utf-8")
    for n, k, ok in rows:
        (d / "suites" / f"{n}.json").write_text(json.dumps(
            {"suite": n, "kind": k, "n": 20, "k": ok, "rate": ok / 20, "wilson95": [0.1, 0.9], "complete": True,
             "conclusive": False, "skipped_reason": None}), encoding="utf-8")
    return rid


def test_reports_list_detail_and_markdown(env):
    c, _, paths = env
    rid = _write_report(paths)
    lst = c.get("/api/eval-reports", params={"task_id": "humanoid_pallet"}).json()
    assert [x["report_id"] for x in lst] == [rid] and lst[0]["status"] == "complete"
    assert c.get("/api/eval-reports", params={"model_id": "other"}).json() == []
    rep = c.get(f"/api/eval-reports/{rid}").json()
    assert rep["weakest"][0]["suite"] == "ood_camera_pose" and rep["weakest"][0]["drop_vs_nominal"] == pytest.approx(0.45)
    md = c.get(f"/api/eval-reports/{rid}/report.md")
    assert md.status_code == 200 and md.headers["content-type"].startswith("text/markdown")
    assert md.headers["content-disposition"] == f'attachment; filename="{rid}.md"'
    assert "ood_camera_pose" in md.text and str(paths.data_root) not in md.text
    assert c.get("/api/eval-reports/nope").status_code == 404
    assert c.get("/api/eval-reports/..%2F..%2Fx/report.md").status_code == 404


def test_sim_in_scripts_dir_overrides_demo_sim(env):
    """STUDIO_SIM_SCRIPTS_DIR có script sim cùng tên (vd. sim giả của test) thì dùng nó thay bản demo trong src."""
    c, app, paths = env
    fake = app.state.eval_service.scripts_dir / "humanoid_pallet_sim_evalproto.py"
    fake.write_text("")
    bypass_robot_checks(app)
    r = c.post("/api/jobs/eval", json={"model_id": a_model(env), "task_id": "humanoid_pallet"})
    assert r.status_code == 200, r.text
    plan = json.loads((paths.results / "evalproto" / r.json()["report_id"] / "plan.json").read_text(encoding="utf-8"))
    assert Path(plan["sim_cmd"][-1]) == fake


# ------------------------------------------------------------------------------------------------ spec 004
def _eval_jobs(paths) -> list[dict]:
    with paths.session() as con:
        return [dict(r) for r in con.execute("SELECT * FROM job WHERE type='eval'")]


def test_gate1_fail_blocks_eval_submit_without_job_or_report(env):
    """X12: model fail cổng 1 (cổng 1 thật: model mẫu lệch camera robot) → 400 nêu kiểm tra fail, không tạo job / report."""
    c, app, paths = env
    mid = a_model(env)
    gate = app.state.gate1_checker.check(mid)
    assert gate.passed is False and "cameras_match" in {x.name for x in gate.checks if x.status == "fail"}
    app.state.eval_service._check_model_fits_task = lambda m, t: None  # để chính cổng 1 là bước chặn
    r = c.post("/api/jobs/eval", json={"model_id": mid, "task_id": "humanoid_pallet"})
    assert r.status_code == 400
    assert "kiểm tra tĩnh" in r.json()["detail"] and "cameras_match" in r.json()["detail"]
    assert _eval_jobs(paths) == []
    assert not (paths.results / "evalproto").exists() or not any((paths.results / "evalproto").iterdir())


class _WarnOnlyGate1:
    def check(self, model_id):
        warn = Gate1Check(name="dataset_current", label="x", status="warn", reason="dataset cũ")
        return Gate1Result(model_id=model_id, ran_at="t", passed=True, checks=[warn], checker="test")


def test_gate1_warn_only_does_not_block_eval(env):
    c, app, paths = env
    app.state.eval_service._check_model_fits_task = lambda m, t: None
    app.state.eval_service.gate1 = _WarnOnlyGate1()
    r = c.post("/api/jobs/eval", json={"model_id": a_model(env), "task_id": "humanoid_pallet"})
    assert r.status_code == 200, r.text
    assert [j["status"] for j in _eval_jobs(paths)] == ["queued"]


def _running_report(paths, rid="humanoid_pallet_m_cancel"):
    """Report runner bị giết giữa chừng: suite chuẩn xong, 2 suite chưa chạy, plan.running kẹt true (spec 004 Q08)."""
    rid = _write_report(paths, rid)
    d = paths.results / "evalproto" / rid
    plan = json.loads((d / "plan.json").read_text(encoding="utf-8"))
    plan["running"] = True
    (d / "plan.json").write_text(json.dumps(plan), encoding="utf-8")
    for n in ("ood_camera_pose", "ood_part_mass"):
        (d / "suites" / f"{n}.json").unlink()
    return rid, d / "suites" / "nominal.json"


def _eval_job_for(app, rid) -> int:
    return app.state.job_runner.submit("eval", rid, ["python", "runner.py"], {"report_id": rid}, gpu=True)


def test_report_not_running_after_eval_job_cancelled(env):
    """Q08: job đã cancelled → report partial, giữ suite đã xong, không ghi lại file suite."""
    c, app, paths = env
    rid, nominal = _running_report(paths)
    before = nominal.read_bytes()
    jid = _eval_job_for(app, rid)
    assert app.state.job_runner.cancel(jid) == "cancelled"
    rep = c.get(f"/api/eval-reports/{rid}").json()
    assert rep["status"] == "partial" and rep["suites_done"] == 1 and rep["suites_total"] == 3
    assert [s["suite"] for s in rep["suites"] if s["complete"]] == ["nominal"]
    assert [x["status"] for x in c.get("/api/eval-reports").json() if x["report_id"] == rid] == ["partial"]
    assert "partial" in c.get(f"/api/eval-reports/{rid}/report.md").text
    assert nominal.read_bytes() == before


@pytest.mark.parametrize("job_status", ["failed", "interrupted", "succeeded"])
def test_report_not_running_after_any_finished_job(env, job_status):
    c, app, paths = env
    rid, _ = _running_report(paths)
    jid = _eval_job_for(app, rid)
    with paths.session() as con:
        con.execute("UPDATE job SET status=? WHERE id=?", (job_status, jid))  # trạng thái worker ghi khi kết thúc
    assert c.get(f"/api/eval-reports/{rid}").json()["status"] == "partial"


def test_report_still_running_while_job_running_or_without_job(env):
    """Đối chứng: job còn chạy → running; report không có job (báo cáo minh họa) → theo plan như cũ."""
    c, app, paths = env
    rid, _ = _running_report(paths)
    assert c.get(f"/api/eval-reports/{rid}").json()["status"] == "running"  # không có job
    jid = _eval_job_for(app, rid)
    with paths.session() as con:
        con.execute("UPDATE job SET status='running' WHERE id=?", (jid,))
    assert c.get(f"/api/eval-reports/{rid}").json()["status"] == "running"

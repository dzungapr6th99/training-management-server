"""Lần kiểm từ cổng vào (src/services/check_service.py): Kiểm tra tĩnh → job test sim → job kiểm tra trên thiết bị → kết luận, đi tiếp khi job
xong. Không cần Isaac / Jetson: job là dòng trong DB mẫu, bản ghi seed là file jsonl viết tay."""
from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from src.models.checks import CheckRequest
from src.models.flow import FlowJobSubmitted
from src.models.review import Gate1Check
from src.models.training import StudioInvalidError
from src.services.check_service import CheckJobs
from src.services.studio_db import StudioPaths
from tests.studio_sample import make_db

OK = [Gate1Check(name="dims_match", label="Số chiều", status="pass", reason="18 = 18")]
SKIP = OK + [Gate1Check(name="onnx_parity", label="So bản nén", status="skip", reason="chờ nối")]
BAD = [Gate1Check(name="state_variance", label="Phương sai", status="fail", reason="9 input phương sai 0")]


class FakeFlow:
    test_seed = 100000

    def __init__(self, paths, device=True):
        self.paths, self.device, self.requests = paths, device, []

    def _job(self, jtype, params):
        with self.paths.session() as con:
            cur = con.execute("INSERT INTO job (type, name, status, params, gpu, created) VALUES (?,?,?,?,1,'t')",
                              (jtype, params.get("tag") or params.get("run"), "queued", json.dumps(params)))
            return cur.lastrowid

    def submit_simtest(self, req):
        self.requests.append(("simtest", req))
        jid = self._job("simtest", {"tag": f"simtest_{req.label}"})
        return FlowJobSubmitted(id=jid, name="x", result="r")

    def submit_deploy_build(self, model_id):
        self.requests.append(("deploy_build", model_id))
        jid = self._job("deploy_build", {"model_id": model_id})
        return FlowJobSubmitted(id=jid, name=model_id, result="r")

    def submit_gate2(self, req):
        self.requests.append(("gate2", req))
        if not self.device:
            raise StudioInvalidError("bỏ qua: máy này không có thiết bị")
        jid = self._job("gate2", {"run": f"{req.label}__jetson"})
        return FlowJobSubmitted(id=jid, name="x", result="r")


class FakeGate1:
    def __init__(self, checks):
        self.checks = checks

    def check(self, mid):
        return None if mid == "missing" else SimpleNamespace(checks=self.checks)


class FakeGate2:
    def __init__(self):
        self.runs = []

    def list_runs(self, model_id=None):
        return self.runs


@pytest.fixture
def env(tmp_path):
    root = tmp_path / "root"
    (root / "logs").mkdir(parents=True)
    paths = StudioPaths(db=make_db(tmp_path / "studio.db"), data_root=root, assets_root=None, train_python=None)

    def build(checks=OK, device=True):
        flow, g2 = FakeFlow(paths, device), FakeGate2()
        return CheckJobs(paths, flow, FakeGate1(checks), g2), flow, g2

    return paths, build


def set_status(paths, jid, status):
    with paths.session() as con:
        con.execute("UPDATE job SET status=? WHERE id=?", (status, jid))


def write_seeds(paths, tag, pattern):
    lines = [json.dumps({"seed": 100000 + i, "success": c == "P", "item": "cola"}) for i, c in enumerate(pattern)]
    (paths.logs / f"eval_{tag}.episodes.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_gate1_failure_stops_before_any_job(env):
    _, build = env
    svc, flow, _ = build(BAD)
    run = svc.create(CheckRequest(model_id="m/030000", task_id="dual_orca_pick"))
    assert run.verdict.status == "not_ready" and flow.requests == []
    assert run.gate1_checks[0].name == "state_variance"


def test_unknown_model_and_rule_set(env):
    _, build = env
    svc, _, _ = build()
    with pytest.raises(LookupError):
        svc.create(CheckRequest(model_id="missing", task_id="dual_orca_pick"))
    with pytest.raises(StudioInvalidError):
        svc.create(CheckRequest(model_id="m/030000", task_id="dual_orca_pick", test_flow_id="nope"))


def test_sim_job_uses_the_rule_set(env):
    _, build = env
    svc, flow, _ = build(SKIP)  # kiểm chưa nối (skip) = cảnh báo, không chặn
    run = svc.create(CheckRequest(model_id="m/030000", task_id="dual_orca_pick"))
    kind, req = flow.requests[0]
    assert kind == "simtest" and req.episodes == 50 and req.max_fails == 10 and req.model_id == "m/030000"
    assert run.verdict.status == "running" and run.simtest_job_id == 1
    assert next(s for s in run.verdict.steps if s.key == "gate1").status == "warn"


def test_shop_routes_one_shared_model_to_every_item(env):
    _, build = env
    svc, flow, _ = build()
    svc.create(CheckRequest(model_id="act_shared/140000", task_id="dual_orca_shop", test_flow_id="quick"))
    req = flow.requests[0][1]
    assert set(req.routes) == {"cola", "soda", "chips", "teddy"} and set(req.routes.values()) == {"act_shared/140000"}
    assert req.episodes == 10 and req.max_fails == 2


def test_progress_then_early_stop_is_final(env):
    paths, build = env
    svc, flow, _ = build()
    run = svc.create(CheckRequest(model_id="m/030000", task_id="dual_orca_pick"))
    set_status(paths, run.simtest_job_id, "running")
    tag = f"simtest_{run.id}"
    write_seeds(paths, tag, "PPFPPFP")
    mid = svc.get(run.id)
    assert mid.verdict.status == "running" and mid.verdict.sim.fails_left == 8 and len(mid.sim_seeds) == 7
    write_seeds(paths, tag, "F" * 11)
    set_status(paths, run.simtest_job_id, "succeeded")  # harness dừng sớm, thoát 0
    done = svc.get(run.id)
    assert done.verdict.status == "not_ready" and done.verdict.sim.stopped_early
    assert [k for k, _ in flow.requests] == ["simtest"]  # không chạy kiểm tra trên thiết bị
    write_seeds(paths, tag, "P" * 50)  # file đổi sau đó: kết luận đã ghi không đổi
    assert svc.get(run.id).verdict.status == "not_ready"


def test_sim_pass_queues_gate2_then_ready(env):
    paths, build = env
    svc, flow, g2 = build()
    run = svc.create(CheckRequest(model_id="m/030000", task_id="dual_orca_pick"))
    write_seeds(paths, f"simtest_{run.id}", "P" * 48 + "FF")
    set_status(paths, run.simtest_job_id, "succeeded")
    mid = svc.get(run.id)
    assert mid.verdict.status == "running" and mid.gate2_job_id is not None
    assert flow.requests[1][0] == "gate2" and flow.requests[1][1].episodes == 50
    assert svc.get(run.id).gate2_job_id == mid.gate2_job_id  # đọc lại không gửi job lần hai
    g2.runs = [SimpleNamespace(run_id=f"{run.id}__jetson", n=50, k=47, infer_ms_p95=121.0)]
    set_status(paths, mid.gate2_job_id, "succeeded")
    done = svc.get(run.id)
    assert done.verdict.status == "ready"
    assert [s.status for s in done.verdict.steps] == ["pass", "pass", "pass"]


def test_no_jetson_needs_more_evidence_with_the_reason(env):
    paths, build = env
    svc, _, _ = build(device=False)
    run = svc.create(CheckRequest(model_id="m/030000", task_id="dual_orca_pick"))
    write_seeds(paths, f"simtest_{run.id}", "P" * 50)
    set_status(paths, run.simtest_job_id, "succeeded")
    v = svc.get(run.id).verdict
    assert v.status == "needs_evidence"
    assert any("không có thiết bị" in r for r in v.reasons)


def test_gate2_job_without_a_result_is_not_a_pass(env):
    paths, build = env
    svc, _, _ = build()
    run = svc.create(CheckRequest(model_id="m/030000", task_id="dual_orca_pick"))
    write_seeds(paths, f"simtest_{run.id}", "P" * 50)
    set_status(paths, run.simtest_job_id, "succeeded")
    gid = svc.get(run.id).gate2_job_id
    set_status(paths, gid, "failed")
    assert svc.get(run.id).verdict.status == "needs_evidence"


def test_job_event_advances_without_anyone_watching(env):
    paths, build = env
    svc, flow, _ = build()
    run = svc.create(CheckRequest(model_id="m/030000", task_id="dual_orca_pick"))
    write_seeds(paths, f"simtest_{run.id}", "P" * 50)
    set_status(paths, run.simtest_job_id, "succeeded")
    svc.on_job_event({"id": run.simtest_job_id}, "finished")
    assert [k for k, _ in flow.requests] == ["simtest", "gate2"]
    svc.on_job_event({"id": 999}, "finished")  # job khác: không làm gì
    assert len(flow.requests) == 2


def test_list_and_bad_ids(env):
    _, build = env
    svc, _, _ = build(BAD)
    a = svc.create(CheckRequest(model_id="m/030000", task_id="dual_orca_pick"))
    [s] = svc.list()
    assert s.id == a.id and s.status == "not_ready" and s.test_flow_name == "Tiêu chuẩn"
    for bad in ("../x", "chk-../../etc", "nope"):
        with pytest.raises(LookupError):
            svc.get(bad)


def test_rule_sets_use_this_machines_test_seeds(env):
    _, build = env
    svc, flow, _ = build()
    flow.test_seed = 700000  # lab đặt bộ test riêng (ADR-015)
    assert {r.sim.seed_start for r in svc.test_flows()} == {700000}


def test_onnx_comparison_runs_before_the_sim(env):
    """Kiểm tra tĩnh chưa có kết quả so bản nén: job CPU đó chạy trước, test sim chỉ xếp hàng khi kiểm tra tĩnh xong."""
    from src.services.deploy_build_check import LABEL, NAME, RERUN
    paths, build = env
    pending = OK + [Gate1Check(name=NAME, label=LABEL, status="skip", reason="Chưa so", next_step=RERUN)]
    svc, flow, _ = build(pending)
    run = svc.create(CheckRequest(model_id="m/030000", task_id="dual_orca_pick"))
    assert [k for k, _ in flow.requests] == ["deploy_build"] and run.build_job_id == 1
    assert run.verdict.status == "running" and run.simtest_job_id is None
    assert svc.get(run.id).simtest_job_id is None  # job còn chờ: chưa đi tiếp
    svc.gate1.checks = OK + [Gate1Check(name=NAME, label=LABEL, status="pass", reason="khớp")]
    set_status(paths, run.build_job_id, "succeeded")
    svc.on_job_event({"id": run.build_job_id}, "finished")
    after = svc.get(run.id)
    assert [k for k, _ in flow.requests] == ["deploy_build", "simtest"]
    assert next(c for c in after.gate1_checks if c.name == NAME).status == "pass"


def test_onnx_mismatch_stops_before_the_sim(env):
    from src.services.deploy_build_check import LABEL, NAME, RERUN
    paths, build = env
    svc, flow, _ = build(OK + [Gate1Check(name=NAME, label=LABEL, status="skip", reason="Chưa so", next_step=RERUN)])
    run = svc.create(CheckRequest(model_id="m/030000", task_id="dual_orca_pick"))
    svc.gate1.checks = OK + [Gate1Check(name=NAME, label=LABEL, status="fail", reason="sai lệch 0.03")]
    set_status(paths, run.build_job_id, "succeeded")
    v = svc.get(run.id).verdict
    assert v.status == "not_ready" and [k for k, _ in flow.requests] == ["deploy_build"]

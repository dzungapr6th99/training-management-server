"""CI của màn Pipeline (CiPipelineService): Static Check chặn phần sau, Noise Check theo tác vụ; ORCA: Jetson không xếp cùng
lúc với test sim mà do lần kiểm gửi khi sim đạt."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from src.models.check_flow import pipeline_test_flow
from src.models.flow import CiPipelineRequest
from src.services.ci_pipeline import CiPipelineService
from src.services.ci_pipeline import ci_orca as _ci_orca


class Checks:
    def __init__(self, run):
        self.run, self.calls = run, []

    def create(self, req, test_flow=None):
        self.calls.append((req, test_flow))
        return self.run


def flow(jetson=True):
    return SimpleNamespace(device_status=lambda: SimpleNamespace(jetson_configured=jetson))


def run(sim=None, build=None, reasons=()):
    return SimpleNamespace(id="chk-1", simtest_job_id=sim, build_job_id=build,
                           verdict=SimpleNamespace(reasons=list(reasons), headline="không chạy được"))


def test_pipeline_flow_requires_jetson_only_when_available():
    assert pipeline_test_flow(True).gate2.required and pipeline_test_flow(True).sim.episodes == 20
    assert not pipeline_test_flow(False).gate2.required


def test_orca_queues_sim_and_waits_for_it_before_jetson():
    checks = Checks(run(sim=41))
    noise, jetson = _ci_orca("act_orca/015000", "dual_orca_pick", "act", flow(), checks)
    req, tf = checks.calls[0]
    assert req.test_flow_id == "pipeline" and tf.gate2.required
    assert (noise.status, noise.job_id) == ("queued", 41)
    assert jetson.status == "waiting" and jetson.job_id is None and "chk-1" in jetson.detail


def test_orca_without_jetson_or_unsupported_family_skips_jetson():
    checks = Checks(run(sim=42))
    _, jetson = _ci_orca("m", "dual_orca_pick", "act", flow(jetson=False), checks)
    assert jetson.status == "skipped" and not checks.calls[0][1].gate2.required
    _, jetson = _ci_orca("m", "dual_orca_pick", "diffusion", flow(), Checks(run(sim=43)))
    assert jetson.status == "skipped" and "ACT" in jetson.detail


def test_orca_sim_not_queued_reports_reason_and_skips_jetson():
    noise, jetson = _ci_orca("m", "dual_orca_pick", "act", flow(), Checks(run(reasons=["thiếu bản nén"])))
    assert noise.status == "failed" and "thiếu bản nén" in noise.detail and jetson.status == "skipped"
    noise, _ = _ci_orca("m", "dual_orca_pick", "act", flow(), Checks(run(build=7)))
    assert (noise.status, noise.job_id) == ("queued", 7)
    noise, _ = _ci_orca("m", "dual_orca_pick", "act", flow(), None)
    assert noise.status == "failed"


# --- CiPipelineService: chuỗi dùng chung cho POST /pipeline/ci và tool start_checkpoint_check ---


def _svc(*, task="franka_shelf_pick", gate_ok=True, local=None, model=True):
    calls = {}
    checker = SimpleNamespace(check=lambda mid: SimpleNamespace(
        passed=gate_ok,
        checks=[SimpleNamespace(status="pass" if gate_ok else "fail", label="Load", reason="hỏng")],
    ))
    reader = SimpleNamespace(get_model=lambda mid: SimpleNamespace(
        model=SimpleNamespace(dataset_id="ds", robot_id="franka_fr3", model_type="act")) if model else None)
    ds_repo = SimpleNamespace(get_dataset=lambda i: SimpleNamespace(task_id=task))

    def shelf_eval(req):
        calls["shelf"] = req
        return SimpleNamespace(id=7, name="shelf")

    flw = SimpleNamespace(submit_shelf_eval=shelf_eval)
    return CiPipelineService(checker, flw, reader, ds_repo, None, local), calls


def test_ci_static_fail_skips_the_rest():
    svc, calls = _svc(gate_ok=False)
    out = svc.run(CiPipelineRequest(model_id="m"))
    assert out.static_check.status == "failed" and "Load: hỏng" in out.static_check.detail
    assert out.noise_check.status == "skipped" and "shelf" not in calls


def test_ci_noise_set_task_passes_benchmark_and_early_stop():
    svc, calls = _svc()
    out = svc.run(CiPipelineRequest(model_id="m", benchmark="v2", early_stop_e01=False))
    assert (out.noise_check.status, out.noise_check.job_id) == ("queued", 7)
    assert calls["shelf"].benchmark == "v2" and calls["shelf"].early_stop_e01 is False


def test_ci_local_task_falls_back_to_the_latest_dev_scenario_set():
    seen = {}
    local = SimpleNamespace(
        list_benchmarks=lambda: [SimpleNamespace(version="v3", split="dev", illustrative=False)],
        latest_version=lambda split: "v3",
        submit_screening=lambda req: seen.setdefault("req", req) and SimpleNamespace(id=9, name="scr"),
    )
    svc, _ = _svc(task="shelfpicking_local_data", local=local)
    out = svc.run(CiPipelineRequest(model_id="m", benchmark="v1"))
    assert out.noise_check.job_id == 9 and seen["req"].version == "v3" and seen["req"].early_stop_e01 is True
    svc, _ = _svc(task="shelfpicking_local_data", local=None)
    assert svc.run(CiPipelineRequest(model_id="m")).noise_check.status == "failed"


def test_ci_unknown_model_is_a_lookup_error():
    svc, _ = _svc(model=False)
    with pytest.raises(LookupError):
        svc.run(CiPipelineRequest(model_id="nope"))


def test_ci_task_without_sim_skips_noise_check_instead_of_running_another_tasks_sim():
    svc, calls = _svc(task="so101_lego_in_box")
    out = svc.run(CiPipelineRequest(model_id="m"))
    assert out.static_check.status == "passed" and out.noise_check.status == "skipped" and "shelf" not in calls

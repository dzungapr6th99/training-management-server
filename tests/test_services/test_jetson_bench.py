"""Job jetson_bench (ADR-025): chia job theo khả năng `jetson_ssh`, cờ hủy qua heartbeat, lưu kết quả, phần thuần của
script đo (cờ optimization profile, đọc log trtexec), runner thoát khi bị thu hồi."""

from __future__ import annotations

import importlib.util
import io
import sys
import urllib.error
from pathlib import Path

import pytest

from src.models.auth import Identity
from src.models.jetson_bench import JetsonBenchRequest
from src.models.runner import (
    RunnerCapabilities,
    RunnerClaimRequest,
    RunnerCreateRequest,
    RunnerFinishRequest,
    RunnerHeartbeatRequest,
)
from src.services.jetson_bench_service import JetsonBenchService
from tests.test_services.test_runner_service import _make_services

ROOT = Path(__file__).resolve().parents[2]


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


BENCH_RESULT = {
    "schema": "jetson-bench-v1", "bundle_id": "franka_turbovla_std", "bundle_version": "franka-probe-20261205-1545",
    "onnx_sha256": "cc25" * 16, "device": {"model": "NVIDIA Jetson AGX Orin Developer Kit", "tensorrt": "TensorRT v100300"},
    "latency": {"16": {"p95_ms": 28.9}}, "p95_ms": 29.5,
    "parity": {"observations": 8, "all_finite": True, "max_abs_by_channel": {"fr3_joint7": 0.0142, "fr3_joint1": 0.0042}},
}
ALICE = Identity(mode="cloudflare", email="alice@lab.vn", role="engineer")


def test_only_runners_with_jetson_claim_bench_jobs(tmp_path: Path) -> None:
    jobs, runners = _make_services(tmp_path)
    bench = JetsonBenchService(jobs, tmp_path / "bench.db")
    plain = runners.authenticate(runners.create_runner(
        ALICE, RunnerCreateRequest(name="gpu", capabilities=RunnerCapabilities(gpu_vram_gb=12.0))).token)
    lab = runners.authenticate(runners.create_runner(
        ALICE, RunnerCreateRequest(name="desk", capabilities=RunnerCapabilities(jetson_ssh=["orin-lab"]))).token)
    job_id = bench.submit(ALICE, JetsonBenchRequest(bundle_dir="/bundles/turbo"))

    assert runners.claim_job(plain, RunnerClaimRequest()).job is None  # không có Jetson: không nhận
    claimed = runners.claim_job(lab, RunnerClaimRequest())
    assert claimed.job is not None and claimed.job.id == job_id
    assert claimed.job.type == "jetson_bench"
    assert claimed.job.params["bundle_dir"] == "/bundles/turbo" and claimed.job.params["lengths"] == [2, 8, 16, 32]


def test_heartbeat_reports_cancel_and_result_is_stored(tmp_path: Path) -> None:
    jobs, runners = _make_services(tmp_path)
    bench = JetsonBenchService(jobs, tmp_path / "bench.db")
    runners.on_bench_result = bench.record_result
    lab = runners.authenticate(runners.create_runner(
        ALICE, RunnerCreateRequest(name="desk", capabilities=RunnerCapabilities(jetson_ssh=["orin-lab"]))).token)
    job_id = bench.submit(ALICE, JetsonBenchRequest(bundle_hf_repo="org/bundles", bundle_hf_revision="abc123"))
    runners.claim_job(lab, RunnerClaimRequest())

    assert runners.heartbeat(lab, RunnerHeartbeatRequest(current_job_id=job_id)).cancel_requested is False
    jobs.cancel(job_id)  # bấm Hủy trên web: job đang ở runner, không có tiến trình ở máy chủ
    assert runners.heartbeat(lab, RunnerHeartbeatRequest(current_job_id=job_id)).cancel_requested is True

    other = bench.submit(ALICE, JetsonBenchRequest(bundle_dir="/b"))
    runners.finish_job(lab, job_id, RunnerFinishRequest(status="cancelled", exit_code=130))
    runners.claim_job(lab, RunnerClaimRequest())
    runners.finish_job(lab, other, RunnerFinishRequest(status="succeeded", result=BENCH_RESULT))

    recs = bench.records()
    assert [r.job_id for r in recs] == [other]  # job bị hủy không lưu kết quả
    r = recs[0]
    assert r.p95_ms == 29.5 and r.passes_latency and r.parity_max_abs == 0.0142 and r.all_finite
    assert r.device == "NVIDIA Jetson AGX Orin Developer Kit" and r.owner_email == ALICE.email and r.runner_name == "desk"
    assert bench.records("franka_turbovla_std")[0].job_id == other and bench.records("khac") == []


def test_request_needs_a_bundle_source() -> None:
    with pytest.raises(ValueError):
        JetsonBenchRequest()
    with pytest.raises(ValueError):
        JetsonBenchRequest(bundle_dir="/b", lengths=[0])


def test_bench_script_profile_and_latency_parsing() -> None:
    jb = _load("jetson_bench")
    inputs = ["state", "image_front", "image_wrist", "input_ids", "attention_mask"]
    assert jb.profile_flags(inputs, [2, 8, 16, 32]) == [
        "--minShapes=input_ids:1x2,attention_mask:1x2", "--optShapes=input_ids:1x16,attention_mask:1x16",
        "--maxShapes=input_ids:1x32,attention_mask:1x32"]
    assert jb.profile_flags(["state", "image_front"], [2, 32]) == []  # ACT: không có input văn bản
    assert jb.shapes_flag(inputs, 15) == ["--shapes=input_ids:1x15,attention_mask:1x15"]
    log = ("[12/10/2026-19:41:59] [I] Latency: min = 28.7808 ms, max = 28.9141 ms, mean = 28.857 ms, median = 28.8599 ms, "
           "percentile(50%) = 28.8599 ms, percentile(95%) = 28.895 ms, percentile(99%) = 28.9043 ms")
    assert jb.parse_latency(log) == {"min_ms": 28.781, "max_ms": 28.914, "mean_ms": 28.857, "p50_ms": 28.86,
                                     "p95_ms": 28.895, "p99_ms": 28.904}
    with pytest.raises(jb.BenchError):
        jb.graph_of({"graphs": {"encoder": {"file": "a"}, "denoise": {"file": "b"}}})  # SmolVLA: chưa hỗ trợ


def test_runner_exits_when_token_revoked(monkeypatch: pytest.MonkeyPatch) -> None:
    gr = _load("gpu_runner")

    def revoked(*_a, **_k):
        raise urllib.error.HTTPError("http://x/api/runners/claim", 401, "Unauthorized", {}, io.BytesIO(b"revoked"))

    monkeypatch.setattr(gr.urllib.request, "urlopen", revoked)
    with pytest.raises(gr.RunnerRevokedError):
        gr.api_call("http://x", "t", "POST", "/api/runners/claim", {})
    jet = gr.jetson_config({"jetson": {"ssh": "u@10.0.0.2", "key": "~/.ssh/k"}})
    assert jet == {"name": "10.0.0.2", "ssh": "u@10.0.0.2", "key": "~/.ssh/k", "remote_dir": "p005-bench"}
    argv = gr.build_jetson_bench_argv({"lengths": [2, 32], "obs_dir": "/o"}, jet, Path("/b"), Path("/j"))
    assert argv[1].endswith("jetson_bench.py") and "--obs-dir" in argv and argv[argv.index("--lengths") + 1] == "2,32"

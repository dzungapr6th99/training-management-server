"""Kiểm tra tĩnh · deploy_build (src/services/deploy_build_check.py): đọc kết quả job so ONNX với PyTorch, chỉ tin khi
checkpoint chưa đổi. Không cần onnxruntime: kết quả là file JSON viết tay như script ghi."""
from __future__ import annotations

import json
import os
from types import SimpleNamespace

import pytest

from src.services.deploy_build_check import check_deploy_build, needs_run, result_path

MODEL_PATH = "outputs/act_x/checkpoints/030000/pretrained_model"


@pytest.fixture
def root(tmp_path):
    ck = tmp_path / MODEL_PATH
    ck.mkdir(parents=True)
    (ck / "model.safetensors").write_bytes(b"weights")
    return tmp_path


def model():
    return SimpleNamespace(id="act_x/030000", path=MODEL_PATH)


def write(root, **over):
    st = (root / MODEL_PATH / "model.safetensors").stat()
    r = {"schema": 1, "rtol": 1e-3, "atol": 1e-4, "runtime": "onnxruntime 1.32.0 CPU",
         "weights": {"file": "model.safetensors", "size": st.st_size, "mtime": int(st.st_mtime)},
         "status": "pass", "samples": [{"seed": 7, "max_abs_error": 3.6e-7, "within_tolerance": True},
                                       {"seed": 31, "max_abs_error": 3.6e-7, "within_tolerance": True}]}
    r.update(over)
    p = result_path(root, "act_x/030000")
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(r), encoding="utf-8")


def test_not_run_yet_is_a_skip_the_check_flow_runs(root):
    c = check_deploy_build(model(), root)
    assert c.status == "skip" and needs_run(c)
    assert "Long" not in (c.next_step or "")  # không còn ghi chú việc nội bộ trên màn


def test_pass_shows_the_measured_error(root):
    write(root)
    c = check_deploy_build(model(), root)
    assert c.status == "pass" and "3.6e-07" in c.summary and "2 mẫu" in c.summary
    assert any("kiểm tra trên thiết bị" in m for m in c.matched)  # nói rõ phạm vi: CPU fp32, không phải Jetson


def test_result_of_an_older_checkpoint_is_not_trusted(root):
    write(root)
    w = root / MODEL_PATH / "model.safetensors"
    w.write_bytes(b"retrained weights")
    os.utime(w, (w.stat().st_atime, w.stat().st_mtime + 60))
    c = check_deploy_build(model(), root)
    assert c.status == "skip" and needs_run(c) and "cũ" in c.reason


def test_mismatch_fails_with_numbers(root):
    write(root, status="fail", reason="ONNX differs from PyTorch on sample 7: max absolute error 0.0312",
          samples=[{"seed": 7, "max_abs_error": 0.0312, "within_tolerance": False}])
    c = check_deploy_build(model(), root)
    assert c.status == "fail" and any("vượt ngưỡng" in d for d in c.details) and c.next_step


def test_item_code_model_is_a_warning_not_a_defect(root):
    write(root, status="unsupported", unsupported="item_code", reason="state has 22 inputs")
    c = check_deploy_build(model(), root)
    assert c.status == "warn" and "mã món" in c.details[0] and not needs_run(c)


def test_missing_checkpoint_is_not_rerun(root):
    m = SimpleNamespace(id="act_y/1", path="outputs/none")
    c = check_deploy_build(m, root)
    assert c.status == "skip" and not needs_run(c)

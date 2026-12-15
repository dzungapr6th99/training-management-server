"""`POST /api/shelf-local/jobs/train` nhận `target` như `POST /api/jobs/train`: 'runner' (web gửi, kèm runner_id) hoặc
'colab'; 'local' là tên cũ của 'runner'."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from src.models.shelf_local import ShelfLocalTrainJobRequest
from src.services.shelf_local_jobs import ShelfLocalJobs


def submit(owner=None, **body):
    fake = SimpleNamespace(jobs=SimpleNamespace(submit_train=Mock(return_value=7)))
    req = ShelfLocalTrainJobRequest(dataset_id="ds_x", run_name="run_x", **body)
    assert ShelfLocalJobs.submit_train_job(fake, req, owner) == 7
    return fake.jobs.submit_train.call_args.kwargs


@pytest.mark.parametrize("target", ["runner", "local", None])
def test_runner_target_passes_owner_and_runner(target):
    body = {"target": target} if target else {}
    kw = submit("a@lab.vn", runner_id="gpu-1", **body)
    assert "target" not in kw  # submit_train mặc định 'runner'
    assert kw["extra_params"] == {"owner_email": "a@lab.vn", "runner_id": "gpu-1"}


def test_colab_target():
    kw = submit("a@lab.vn", target="colab", runner_id="gpu-1")
    assert kw["target"] == "colab" and "extra_params" not in kw


def test_runner_without_owner_or_runner_has_no_extra():
    assert "extra_params" not in submit(target="runner")

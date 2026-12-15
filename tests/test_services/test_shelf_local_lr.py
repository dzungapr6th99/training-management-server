"""Learning rate tuỳ chọn của job train (spec 008, mục Nâng cao): không chọn thì lệnh train như bản cũ."""

from __future__ import annotations

import pytest

from src.models.training import StudioInvalidError
from tests.test_services.test_studio_jobs import env, runners  # noqa: F401  (fixture)

ARGS = {"dataset_id": "yellowarm_pallet_l1", "model_type": "act", "steps": 100, "batch_size": 8, "run_name": "run1"}


def test_lr_flag_only_when_given(env):  # noqa: F811
    *_, make = env
    r = make()
    cmd, params = r.build_train(**ARGS)
    assert not any(c.startswith("--policy.optimizer_lr") for c in cmd) and "lr" not in params
    cmd, params = r.build_train(**ARGS, lr=5e-5)
    assert "--policy.optimizer_lr=5e-05" in cmd and params["lr"] == 5e-5
    with pytest.raises(StudioInvalidError, match="learning rate"):
        r.build_train(**ARGS, lr=2.0)


def test_save_freq_default_and_override(env):  # noqa: F811
    *_, make = env
    r = make()
    cmd, params = r.build_train(**{**ARGS, "steps": 8000})
    assert "--save_freq=8000" in cmd and "save_freq" not in params
    cmd, params = r.build_train(**{**ARGS, "steps": 8000}, save_freq=2000)
    assert "--save_freq=2000" in cmd and params["save_freq"] == 2000

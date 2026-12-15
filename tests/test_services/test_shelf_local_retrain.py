"""Vòng train lại của tác vụ shelfpicking_local_data (spec 008, US7): đề xuất phạm vi, nối job dữ liệu → train bằng bộ theo
dõi đọc bảng `job` (không sửa StudioJobs). Hàng đợi, kho model, cổng 1 là bản giả."""

from __future__ import annotations

import json

import pytest

from src.models.shelf_local import RetrainRequest, ShelfLocalTrainRequest
from src.services import shelf_local as sl
from src.services.shelf_local_jobs import ShelfLocalJobs
from src.services.shelf_scope import check_ranges
from tests.test_services.test_flow_jobs import (  # noqa: F401
    FakeJobs,
    make,  # noqa: F401  (fixture)
    model,
)

R = {g: [25.0, 75.0] for g in sl.GROUPS}


def suite(name, state, weak_in, side=None, k=12, n=20):
    return {"suite": name, "state": state, "k": k, "n": n, "weak_in": weak_in, "weak_side": side or {},
            "by_label": {"id": {"k": 10, "n": 10}, "ood": {"k": k - 10, "n": n - 10}}}


def test_propose_widens_toward_the_weak_side_and_adds_demos():
    res = {"suites": [suite("E07", "needs_more", "ood", {"visual": "high"}), suite("E04", "weak", "id", k=9),
                      suite("E01", "strong", None, k=20)]}
    p = sl.propose_retrain(res, R, 50)
    assert p["ranges_new"]["visual"] == [25.0, 85.0] and p["ranges_new"]["spatial"] == [25.0, 75.0]
    assert p["demos"] == 100 and [c["group"] for c in p["changes"]] == ["visual"]
    assert "E07" in p["changes"][0]["reason"] and not check_ranges({g: tuple(v) for g, v in p["ranges_new"].items()})


def test_propose_clamps_to_keep_ood_band_and_skips_unknown_ranges():
    res = {"suites": [suite("E08", "weak", "ood", {"physical": "high"})]}
    p = sl.propose_retrain(res, {**R, "physical": [15.0, 85.0]}, 50)
    assert p["ranges_new"]["physical"] == [15.0, 85.0] and any("physical" in w for w in p["warnings"])
    p = sl.propose_retrain(res, None, 50)
    assert p["changes"] == [] and any("không biết khoảng" in w for w in p["warnings"])


class TrainJobs(FakeJobs):
    def __init__(self):
        super().__init__()
        self.trains = []

    def submit_train(self, dataset_id, model_type, steps, batch_size, run_name, init_model_id=None,
                     validation_dataset_id=None, validation_holdout=None, lr=None, save_freq=None, episodes=None,
                     extra_params=None, mode_id=None, modules=None, params=None):
        extra = {k: v for k, v in (("save_freq", save_freq), ("params", extra_params)) if v}
        policy = {k: v for k, v in (("mode_id", mode_id), ("modules", modules), ("params", params)) if v is not None}
        if policy:
            extra["policy"] = policy
        self.trains.append(dict(dataset_id=dataset_id, model_type=model_type, init=init_model_id,
                                val=validation_dataset_id, lr=lr, **extra,
                                **({"episodes": episodes} if episodes is not None else {})))
        return 100 + len(self.trains)


def write_pool(root, n=40):
    """Kho giả: episode i có ánh sáng = 10 + 2i (10–88), các nhóm khác 50."""
    d = root / "datasets" / "raw" / "shelf_local_pool"
    d.mkdir(parents=True, exist_ok=True)
    eps = [{"file": f"episode_{i:06d}.npz", "seed": i,
            "scope": {"visual": 10.0 + 2 * i, "spatial": 50.0, "geometry": None, "physical": 50.0}} for i in range(n)]
    (d / "pool_index.json").write_text(json.dumps({"per_episode": eps, "groups": {}}))


@pytest.fixture
def retrain(make, tmp_path):  # noqa: F811
    for s in ("shelf_local_sim.py", "shelf_local_eval.py", "shelf_local_pipeline.py", "shelf_local_select.py"):
        (tmp_path / "scripts" / s).write_text("")
    flow, _, root = make(models={"act_local/030000": model("act_local", robot="franka_fr3")})
    jobs = TrainJobs()
    flow.jobs = jobs
    svc = ShelfLocalJobs(flow)
    write_pool(root)
    return svc, jobs, flow


def set_status(flow, jid, status):
    with flow.paths.session() as con:
        con.execute("INSERT OR REPLACE INTO job (id, type, name, status, command, params, gpu, created) "
                    "VALUES (?, 'generate', 'x', ?, '[]', '{}', 1, '2026-12-01')", (jid, status))


def test_select_from_pool_filters_shuffles_and_splits():
    eps = [{"file": f"e{i:03d}", "scope": {"visual": float(i), "spatial": 50.0, "geometry": None}} for i in range(100)]
    r = {"visual": [25, 75], "spatial": [25, 75]}
    a = sl.select_from_pool(eps, r, 20, seed=7)
    assert a["available"] == 51 and len(a["train_files"]) == 16 and len(a["val_files"]) == 4
    assert not set(a["train_files"]) & set(a["val_files"])
    assert all(25 <= int(f[1:]) <= 75 for f in a["train_files"] + a["val_files"])
    assert sl.select_from_pool(eps, r, 20, seed=7) == a and sl.select_from_pool(eps, r, 20, seed=8) != a
    with pytest.raises(ValueError, match="51"):
        sl.select_from_pool(eps, r, 52, seed=1)


def test_retrain_selects_from_pool_then_trains_once_with_lr(retrain):
    svc, jobs, flow = retrain
    plan = svc.submit_retrain(RetrainRequest(parent_model_id="act_local/030000", version="v1", ranges=R, demos=20,
                                             steps=500, name="v2", lr=5e-5, seed=3))
    assert [j["params"]["preset"] for j in jobs.jobs] == ["select"] and plan.available == 25
    assert plan.train_set == "shelf_local_v2" and plan.val_set == "shelf_local_v2val" and plan.status == "generating"
    svc.tick()
    assert jobs.trains == []
    set_status(flow, 1, "succeeded")
    svc.tick()
    svc.tick()  # gọi lại không xếp trùng
    assert jobs.trains == [{"dataset_id": "shelf_local_v2", "model_type": "act", "init": "act_local/030000",
                            "val": "shelf_local_v2val", "lr": 5e-5}]
    set_status(flow, 101, "succeeded")
    done = svc.retrain_plan(plan.plan_id)
    assert done.status == "done" and done.model_id == "retrain_v2/000500" and done.run_name == "retrain_v2"


def test_new_train_plan_has_no_parent_and_listed(retrain):
    svc, jobs, flow = retrain
    plan = svc.submit_train_plan(ShelfLocalTrainRequest(model_type="smolvla", ranges=R, demos=10, steps=200, name="n1"))
    assert plan.parent_model_id is None and plan.run_name == "train_n1" and plan.seed is not None
    set_status(flow, 1, "succeeded")
    svc.tick()
    assert jobs.trains == [{"dataset_id": "shelf_local_n1", "model_type": "smolvla", "init": None,
                            "val": "shelf_local_n1val", "lr": None}]
    assert [p.plan_id for p in svc.list_plans()] == [plan.plan_id]


def test_plan_fails_on_select_failure_and_checks_pool(retrain):
    svc, jobs, flow = retrain
    plan = svc.submit_retrain(RetrainRequest(parent_model_id="act_local/030000", version="v1", ranges=R, demos=20,
                                             steps=500, name="v3"))
    set_status(flow, 1, "failed")
    svc.tick()
    assert svc.retrain_plan(plan.plan_id).status == "failed" and jobs.trains == []
    with pytest.raises(Exception, match="25"):  # kho chỉ có 25 episode trong 25–75
        svc.submit_retrain(RetrainRequest(parent_model_id="act_local/030000", version="v1", ranges=R, demos=26,
                                          steps=500, name="v4"))
    bad = json.loads(json.dumps(R))
    bad["visual"] = [0, 100]
    with pytest.raises(Exception, match="phạm vi"):
        svc.submit_retrain(RetrainRequest(parent_model_id="act_local/030000", version="v1", ranges=bad, demos=10,
                                          steps=500, name="v5"))


def test_pool_status_and_build(retrain, tmp_path):
    svc, jobs, flow = retrain
    st = svc.pool_status()
    assert st.status == "ready" and len(st.episodes) == 40 and st.band == [10.0, 90.0]
    with pytest.raises(Exception, match="cố định"):
        from src.models.shelf_local import ShelfLocalPoolRequest

        svc.submit_pool(ShelfLocalPoolRequest(demos=1000))

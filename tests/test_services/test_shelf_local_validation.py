"""Kho validation cố định của tác vụ shelfpicking_local_data (spec 008, US9): lọc kịch bản dev theo khoảng huấn luyện,
giới hạn số trial theo số còn lại (không sinh thêm), xem trước ở bước Chuẩn bị, train lại từ đầu."""

from __future__ import annotations

import json

import pytest

from src.models.shelf_local import FilterPreviewRequest, RetrainRequest, ShelfLocalScreeningRequest
from src.services import shelf_local as sl
from src.services.shelf_local_jobs import ShelfLocalJobs
from tests.test_services.test_flow_jobs import make, model  # noqa: F401  (fixture `make`)
from tests.test_services.test_shelf_local_retrain import R, TrainJobs, set_status, write_pool  # noqa: F401


def scenes(suite, values, key="visual"):
    return [{"id": f"{suite}-dev-{i}", "suite": suite, "feasible": True, "scope": {key: float(v)}}
            for i, v in enumerate(values)]


def test_scene_in_ranges_maps_scene_keys_to_groups():
    r = {"visual": [25, 75], "spatial": [25, 75]}
    assert sl.scene_in_ranges({"spatial_behind": 60.0, "visual": 50.0}, r)
    assert not sl.scene_in_ranges({"spatial_jitter": 80.0}, r)
    assert sl.scene_in_ranges({"physical": 95.0, "geometry": None}, r)  # nhóm không có trong khoảng: không lọc
    assert sl.scene_in_ranges({"visual": 5.0}, None)


def test_plan_trials_caps_by_in_range_unused_and_reports_short():
    by = {"E07": scenes("E07", [10, 30, 40, 50, 60, 85]), "E01": scenes("E01", [50, 50, 50])}
    p = sl.plan_trials(by, {"E07-dev-1"}, {"visual": [25, 75]}, {"E07": 5, "E01": 2})
    assert p["take"] == {"E07": 3, "E01": 2} and p["short"] == {"E07": 3}
    assert set(p["skip"]) == {"E07-dev-0", "E07-dev-1", "E07-dev-5"}
    assert sl.plan_trials(by, set(), {"visual": [25, 75]}, {"E07": 0})["take"] == {}


def test_validation_counts_flags_suites_under_target():
    v = sl.validation_counts({"E07": scenes("E07", [30] * 25), "E08": scenes("E08", [90] * 30, "physical")},
                             {"physical": [25, 75], "visual": [25, 75]})
    assert v["by_suite"] == {"E07": 25, "E08": 0} and v["short"] == ["E08"] and v["target"] == 20


@pytest.fixture
def svc(make, tmp_path):  # noqa: F811
    for s in ("shelf_local_sim.py", "shelf_local_eval.py", "shelf_local_pipeline.py", "shelf_local_select.py"):
        (tmp_path / "scripts" / s).write_text("")
    flow, jobs0, root = make(models={"act_local/030000": model("act_local", robot="franka_fr3")})
    jobs = TrainJobs()
    flow.jobs = jobs
    write_pool(root)
    for split, vals in (("dev", [10 + 3 * i for i in range(27)]), ("test", [5, 95, 2])):
        d = root / "benchmarks" / sl.TASK / "v2" / split
        (d / "scenes").mkdir(parents=True)
        (d / "manifest.json").write_text(json.dumps({"map": "local-map-v2", "fc_version": "fc-v1"}))
        for s in ("E07", "E01"):
            (d / "scenes" / f"{s}.jsonl").write_text("".join(
                json.dumps({**x, "id": x["id"].replace("dev", split)}) + "\n" for x in scenes(s, vals)))
    return ShelfLocalJobs(flow), jobs, flow, root


def write_dataset(root, name, files):
    meta = root / "datasets" / "lerobot" / name / "meta"
    meta.mkdir(parents=True, exist_ok=True)
    (meta / "selection.json").write_text(json.dumps({"pool": "shelf_local_pool", "files": files}))


def test_filter_preview_counts_dataset_episodes_and_validation(svc):
    s, _, _, root = svc
    write_dataset(root, "shelf_local_all", [f"episode_{i:06d}.npz" for i in range(40)])
    p = s.filter_preview(FilterPreviewRequest(dataset_id="shelf_local_all", ranges=R, demos=20))
    assert p.has_dr and p.total == 40 and p.available == 25 and p.ok and p.val_version == "v2"
    assert p.val_by_suite["E07"] == 17 and "E07" in p.val_short
    # bước train không cảnh báo theo suite (validation của job train là val loss trên episode): chỉ khi phần đó quá nhỏ
    assert not any("E07" in w for w in p.warnings)
    assert (p.train_episodes, p.val_episodes) == (20, 0) and any("không có episode validation" in w for w in p.warnings)
    h = s.filter_preview(FilterPreviewRequest(dataset_id="shelf_local_all", ranges=R, demos=20, validation_holdout=0.1))
    assert (h.train_episodes, h.val_episodes) == (18, 2) and not any("validation" in w for w in h.warnings)
    assert p.test_by_suite["E07"] == 3
    q = s.filter_preview(FilterPreviewRequest(dataset_id="shelf_local_all", ranges=R, demos=26))
    assert not q.ok and any("25" in w for w in q.warnings)
    none = s.filter_preview(FilterPreviewRequest(dataset_id="khong_co_dr", ranges=R))
    assert not none.has_dr and not none.ok and any("DR" in w for w in none.warnings)


def test_screening_draws_noise_in_training_ranges_on_saved_layouts(svc, monkeypatch):
    """spec 009: biết khoảng train → lighting rút trong khoảng lúc đánh giá trên mọi bố cục đã kiểm (dùng chung giữa
    suite), nên E07 có đủ 20 trial dù chỉ 17 kịch bản E07 có giá trị lưu trong 25–75."""
    s, jobs, flow, root = svc
    monkeypatch.setattr(flow, "_train_ranges", lambda m: {"visual": [25, 75]})
    s.submit_screening(ShelfLocalScreeningRequest(version="v2", model_id="act_local/030000", trials_per_suite=20,
                                                  suites=["E07"]))
    run_file = next((root / "results" / sl.TASK / "v2" / "dev").glob("*/runs/*-screening.json"))
    run = json.loads(run_file.read_text())
    assert run["suites"] == {"E07": 20} and run["requested"] == {"E07": 20} and run["short"] == {}
    trials = json.loads((run_file.parent / f"{run['run_id']}.trials.used.json").read_text())
    assert len(trials) == 20 and all(25 <= t["scope"]["visual"] <= 75 for t in trials)


def test_retrain_from_scratch_keeps_parent_for_comparison(svc):
    s, jobs, flow, _ = svc
    plan = s.submit_retrain(RetrainRequest(parent_model_id="act_local/030000", version="v2", ranges=R, demos=10,
                                           steps=100, name="sc", from_checkpoint=False))
    assert plan.parent_model_id == "act_local/030000" and plan.init_model_id is None
    set_status(flow, 1, "succeeded")
    s.tick()
    assert jobs.trains[0]["init"] is None


def test_dataset_from_pool_is_train_only_and_train_job_passes_lr(svc):
    from src.models.shelf_local import ShelfLocalDatasetRequest, ShelfLocalTrainJobRequest
    from src.models.training import StudioInvalidError

    s, jobs, flow, root = svc
    out = s.submit_dataset(ShelfLocalDatasetRequest(name="d1", ranges=R, demos=25, seed=1))
    assert out.result == "datasets/lerobot/shelf_local_d1" and jobs.jobs[-1]["params"]["preset"] == "select"
    sel = json.loads((root / "results" / sl.TASK / "selections" / "d1.json").read_text())
    assert len(sel["train_files"]) == 25 and sel["val_files"] == []
    s.submit_train_job(ShelfLocalTrainJobRequest(dataset_id="shelf_local_d1", run_name="r1", steps=10, lr=1e-4,
                                                 init_model_id="act_local/030000"))
    assert jobs.trains[-1] == {"dataset_id": "shelf_local_d1", "model_type": "act", "init": "act_local/030000",
                               "val": None, "lr": 1e-4}
    # learning rate / lưu checkpoint dùng được cho dataset của mọi tác vụ (form Huấn luyện dùng chung route này)
    s.submit_train_job(ShelfLocalTrainJobRequest(dataset_id="dual_orca_pick_v1_all", run_name="r2", lr=2e-4))
    assert jobs.trains[-1]["dataset_id"] == "dual_orca_pick_v1_all" and jobs.trains[-1]["lr"] == 2e-4
    from src.models.shelf_local import PhaseSamplingFilter, TrainFilter

    with pytest.raises(StudioInvalidError, match="Franka"):  # khâu tách theo lệnh kẹp action[7] của tay Franka
        s.submit_train_job(ShelfLocalTrainJobRequest(
            dataset_id="dual_orca_pick_v1_all", run_name="r3",
            filter=TrainFilter(phase_sampling=PhaseSamplingFilter(targets={"reach": 0.4}))))


def test_parent_of_reads_init_path_of_train_job(svc):
    s, jobs, flow, _ = svc
    with flow.paths.session() as con:
        con.execute("INSERT INTO job (id, type, name, status, command, params, gpu, created) VALUES "
                    "(50, 'train', 'r2', 'succeeded', '[]', ?, 1, '2026-12-01')",
                    (json.dumps({"run": "r2", "init": "outputs/act_local/checkpoints/030000/pretrained_model"}),))
    assert s.parent_of("r2/000800") == "act_local/030000"
    assert s.parent_of("nobody/000001") is None

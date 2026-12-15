"""Service đọc của Training app (US1, tasks T015) trên DB mẫu — không cần dữ liệu thật hay GPU."""

import json
import os
import sqlite3

import pytest

from src.models.training import StudioUnavailableError
from src.services.studio_db import StudioPaths
from src.services.studio_repository import SqliteStudioRepository


@pytest.fixture
def repo(studio):
    return SqliteStudioRepository(studio.paths)


def test_overview_counts_and_can_train(repo, studio, tmp_path):
    ov = repo.overview()
    assert ov.counts["dataset"] == 3 and ov.counts["model"] >= 2
    assert {k.kind for k in ov.evals_by_kind} == {"eval", "expert"}
    assert [a.slot for a in ov.assignments] and ov.root == str(studio.tree.data_root)
    assert ov.can_train is False  # chưa cấu hình STUDIO_TRAIN_PYTHON
    py = tmp_path / "python.exe"
    py.write_text("")
    assert SqliteStudioRepository(studio.tree.paths(studio.db, train_python=py)).overview().can_train is True


def test_overview_on_empty_db(empty_studio):
    ov = SqliteStudioRepository(empty_studio.paths).overview()
    assert ov.indexed_at is None and ov.counts == {} and ov.latest_evals == []


def test_robots_assets_counts_and_hidden(repo):
    robots = {r.id: r for r in repo.list_robots()}
    assert "openarm" not in robots  # bị ẩn
    ya = robots["humanoid_yellowarm"]
    assert ya.assets_complete and ya.missing_assets == []
    assert ya.n_datasets == 2 and ya.assignment == {"model": "smolvla_pallet_l1/000200", "dataset": "yellowarm_pallet_l1"}
    assert robots["yellowarm_orca_left"].missing_assets == ["urdf", "usd"]
    assert "openarm" in {r.id for r in repo.list_robots(include_hidden=True)}


def test_robot_detail_compat_history_and_missing(repo):
    d = repo.get_robot("humanoid_yellowarm")
    assert d.robot.embodiment == {"arms": 2, "dof_per_arm": 8}
    compat = {x.id: x.compat for x in d.datasets}
    assert compat["yellowarm_pallet_l1"] == []
    assert compat["yellowarm_pallet_l1_dropframes"] == ["dataset là bản cũ đã được thay thế"]
    assert [h.ref_id for h in d.history] == ["smolvla_pallet_l1/000200", "smolvla_pallet_l1/000100"]
    assert set(d.assignment) == {"model", "dataset"}
    assert isinstance(d.tasks[0].levels, str)  # bản cũ trả chuỗi JSON thô ở đây
    assert repo.get_robot("nope") is None


def test_tasks_decoded_with_counts(repo):
    tasks = {t.id: t for t in repo.list_tasks()}
    assert tasks["humanoid_pallet"].levels == [1, 2]
    assert tasks["humanoid_pallet"].n_datasets == 2 and tasks["humanoid_pallet"].n_evals == 4
    assert list(tasks)[0] in {"dual_orca_pick", "humanoid_pallet"}  # task active lên trước


def test_runs_and_run_detail(repo):
    runs = repo.list_runs()
    assert [r.id for r in runs] == ["smolvla_pallet_l1"] and runs[0].finished is True
    d = repo.get_run("smolvla_pallet_l1")
    assert [m.checkpoint for m in d.models] == ["000100", "000200"]
    assert {e.tag for e in d.evals} == {"eval_l1_color", "eval_l1_shape", "eval_l1_short"}
    assert repo.get_run("nope") is None


def test_models_filters_and_extras(repo):
    models = {m.id: m for m in repo.list_models()}
    assert models["smolvla_pallet_l1/000200"].assigned_to == ["humanoid_yellowarm"]
    assert models["smolvla_pallet_l1/000200"].n_evals == 2
    assert models["smolvla_pallet_l1/000100"].name == "checkpoint đầu"
    assert {m.status for m in repo.list_models(only_final=True)} <= {"final", "custom"}


def test_model_detail_fit_and_missing(repo):
    d = repo.get_model("smolvla_pallet_l1/000200")
    assert d.run.finished == 1  # giá trị thô như bản cũ
    fit = {r.id: r.problems for r in d.robots}
    assert fit["humanoid_yellowarm"] == []
    assert "state 16-D ≠ robot 8-D" in fit["yellowarm"]
    assert repo.get_model("nope") is None


def test_evals_filters_and_wilson_flag(repo):
    assert len(repo.list_evals()) == 4
    assert [e.tag for e in repo.list_evals(kind="expert")] == ["expert_l1"]
    assert [e.tag for e in repo.list_evals(level=1, split="train", kind="eval")] == ["eval_l1_short"]
    flags = {e.tag: e.wilson_ok for e in repo.list_evals(kind="eval")}
    assert flags == {"eval_l1_color": 1, "eval_l1_shape": 1, "eval_l1_short": 0}


def test_eval_compare_marks_odd_conditions(repo):
    cmp = repo.compare_evals(task="humanoid_pallet", level=None, kind="eval")
    comparable = {r.tag: r.comparable for r in cmp.rows}
    assert comparable == {"eval_l1_color": True, "eval_l1_shape": True, "eval_l1_short": False}
    assert cmp.reference_conditions["1"].episode_seconds == 30.0


def test_jobs_list_hides_command_detail_has_it(repo):
    jobs = repo.list_jobs()
    assert [j.id for j in jobs] == [2, 1]
    assert "command" not in jobs[0].model_dump()
    assert repo.get_job(1).command[0] == "python" and repo.get_job(1).gpu is True
    assert repo.get_job(99) is None


def test_empty_db_lists_are_empty(empty_studio):
    repo = SqliteStudioRepository(empty_studio.paths)
    assert repo.list_robots() == [] and repo.list_tasks() == [] and repo.list_runs() == []
    assert repo.list_models() == [] and repo.list_evals() == [] and repo.list_jobs() == []


def test_missing_db_raises_unavailable(tmp_path):
    repo = SqliteStudioRepository(StudioPaths(db=tmp_path / "absent.db"))
    for call in (repo.overview, repo.list_robots, repo.list_jobs):
        with pytest.raises(StudioUnavailableError, match="STUDIO_DB_PATH"):
            call()


def test_reads_never_write(repo, studio):
    with repo._connect() as con, pytest.raises(sqlite3.OperationalError):
        con.execute("DELETE FROM robot")


def _add_job(db, status, params, result=None):
    con = sqlite3.connect(db)
    try:
        cur = con.execute(
            "INSERT INTO job (type, name, status, params, result) VALUES ('gate2', 'g2', ?, ?, ?)",
            (status, json.dumps(params), None if result is None else json.dumps(result)),
        )
        con.commit()
        return cur.lastrowid
    finally:
        con.close()


def test_running_flow_job_shows_live_steps(repo, studio):
    """Job nhiều bước đang chạy: `result.steps` lấy từ status.json mà flow_runner ghi, để web thấy tiến độ thật."""
    rel = "logs/studio/gate2/g2_run/status.json"
    path = studio.tree.data_root / rel
    path.parent.mkdir(parents=True)
    steps = [{"name": "export m", "state": "done"}, {"name": "deploy m", "state": "running"},
             {"name": "sim trên máy này, model trên Jetson", "state": "pending"}]
    path.write_text(json.dumps({"steps": steps, "updated": "2026-11-26T10:00:00"}), encoding="utf-8")
    jid = _add_job(studio.db, "running", {"status": rel})

    listed = {j.id: j for j in repo.list_jobs()}[jid]
    assert listed.result == {"steps": steps, "live": True}
    assert repo.get_job(jid).result == {"steps": steps, "live": True}


def test_live_steps_leave_finished_missing_and_outside_alone(repo, studio, tmp_path):
    done = _add_job(studio.db, "succeeded", {"status": "logs/x/status.json"}, {"steps": [], "result": "r.json"})
    missing = _add_job(studio.db, "running", {"status": "logs/none/status.json"})
    outside = tmp_path / "outside.json"
    outside.write_text(json.dumps({"steps": [{"name": "x", "state": "done"}]}), encoding="utf-8")
    rel_out = os.path.relpath(outside, studio.tree.data_root)  # "../../outside.json": file có thật, ngoài data root
    escape = _add_job(studio.db, "running", {"status": rel_out})
    no_param = _add_job(studio.db, "running", {"label": "g2"})

    jobs = {j.id: j for j in repo.list_jobs()}
    assert jobs[done].result == {"steps": [], "result": "r.json"}  # job xong: result thật, không đọc lại file
    assert jobs[missing].result is None
    assert jobs[escape].result is None  # đường dẫn ra ngoài STUDIO_DATA_ROOT không được đọc
    assert jobs[no_param].result is None

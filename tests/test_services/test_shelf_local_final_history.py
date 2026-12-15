"""Per-rule Final lock and historical evidence; service tests without GPU/simulation."""
import json

import pytest

from src.models.shelf_local import ShelfLocalFinalTestRequest
from src.models.training import StudioConflictError, StudioInvalidError
from src.services import shelf_local as sl
from src.services.review_evidence import ReviewEvidenceService
from tests.test_services.test_flow_jobs import make  # noqa: F401
from tests.test_services.test_shelf_local_jobs import (  # noqa: F401
    _job_row,
    _ready_for_final,
    local,
)

MID = "act_local/030000"


def files(svc):
    return svc.runs_dir("v1", "test", svc._label(MID))


def record(svc, job_id, success=True, visual=50):
    run = next(r for r in svc._runs("v1", "test", svc._label(MID)) if r["job_id"] == job_id)
    (files(svc) / f"{run['run_id']}.jsonl").write_text(json.dumps({
        "scenario": "same-scene", "suite": "E01", "success": success, "stage": "placed", "fc": {},
        "scope": {"visual": visual}, "split": "test", "part": "id"}) + "\n", encoding="utf8")


def legacy(svc, root, *, missing_job_id=False):
    req = _ready_for_final(svc, root)
    out = svc.submit_final_test(ShelfLocalFinalTestRequest(**req), None)
    _job_row(svc, out.id, "done")
    record(svc, out.id)
    path = root / "results" / sl.TASK / "v1" / "test" / "freezes.jsonl"
    freeze = svc._freezes("v1")[-1]
    freeze.pop("trial_rule")
    freeze["sim_version"] = freeze["sim_version"].rsplit("+", 1)[0]
    if missing_job_id:
        freeze.pop("job_id")
    path.write_text(json.dumps(freeze) + "\n", encoding="utf8")
    for p in files(svc).glob("*-final.json"):
        run = json.loads(p.read_text(encoding="utf8"))
        run["sim_version"] = freeze["sim_version"]
        run["freeze"] = freeze
        p.write_text(json.dumps(run), encoding="utf8")
    return req, out, path


def e01(ft):
    return next(s for s in ft.result.suites if s.suite == "E01")


@pytest.mark.parametrize("missing_job_id", [False, True])
def test_old_evidence_remains_visible_and_rule_change_allows_rerun(local, missing_job_id):  # noqa: F811 (imported pytest fixture)
    svc, _, root = local
    _, old, path = legacy(svc, root, missing_job_id=missing_job_id)
    before = path.read_bytes()
    ft = svc.final_test("v1", MID)
    assert (e01(ft).k, e01(ft).n, ft.job_id, ft.can_rerun) == (1, 1, old.id, True)
    assert ft.freeze["rerun_reason"] == "rule_changed"
    assert path.read_bytes() == before  # GET never migrates or overwrites history


@pytest.mark.parametrize("missing_job_id", [False, True])
def test_new_attempt_keeps_old_result_until_first_trial_then_locks_without_mixing(local, missing_job_id):  # noqa: F811 (imported pytest fixture)
    svc, _, root = local
    req, old, path = legacy(svc, root, missing_job_id=missing_job_id)
    before = path.read_bytes()
    new = svc.submit_final_test(ShelfLocalFinalTestRequest(**req), None)
    _job_row(svc, new.id, "queued")
    ft = svc.final_test("v1", MID)
    assert (ft.job_id, ft.trials, ft.can_rerun) == (new.id, 0, False)
    assert (e01(ft).k, e01(ft).n) == (1, 1)
    assert ft.freeze["showing_previous_result"] and ft.freeze["result_job_id"] == old.id
    with pytest.raises(StudioConflictError):
        svc.submit_final_test(ShelfLocalFinalTestRequest(**req), None)
    record(svc, new.id, success=False)
    _job_row(svc, new.id, "failed")
    ft = svc.final_test("v1", MID)
    assert (e01(ft).k, e01(ft).n, ft.can_rerun) == (0, 1, False)
    assert not ft.freeze["showing_previous_result"]
    assert path.read_bytes().startswith(before) and len(svc._freezes("v1")) == 2
    with pytest.raises(StudioConflictError):
        svc.submit_final_test(ShelfLocalFinalTestRequest(**{**req, "threshold": 0.7}), None)


def test_empty_new_attempt_can_retry_despite_old_trials(local):  # noqa: F811 (imported pytest fixture)
    svc, _, root = local
    req, old, _ = legacy(svc, root)
    new = svc.submit_final_test(ShelfLocalFinalTestRequest(**req), None)
    _job_row(svc, new.id, "cancelled")
    ft = svc.final_test("v1", MID)
    assert (ft.trials, ft.can_rerun, e01(ft).n) == (0, True, 1)
    assert ft.freeze["result_job_id"] == old.id and ft.freeze["rerun_reason"] == "empty_attempt"
    evidence = ReviewEvidenceService.__new__(ReviewEvidenceService)
    evidence.local = svc
    stage = evidence._local_final(MID, "v1", 0.8, "")
    assert stage.status == "stopped" and stage.blocks
    retry = svc.submit_final_test(ShelfLocalFinalTestRequest(**req), None)
    assert retry.id != new.id
    assert svc._freezes("v1")[-1]["replaces_job_id"] == new.id


def test_active_legacy_final_blocks_parallel_new_final(local):  # noqa: F811 (imported pytest fixture)
    svc, _, root = local
    req, old, _ = legacy(svc, root)
    _job_row(svc, old.id, "running")
    assert not svc.final_test("v1", MID).can_rerun
    with pytest.raises(StudioConflictError):
        svc.submit_final_test(ShelfLocalFinalTestRequest(**req), None)


def test_old_screening_does_not_qualify_for_new_final(local):  # noqa: F811 (imported pytest fixture)
    svc, _, root = local
    req, _, _ = legacy(svc, root)
    for p in svc.runs_dir("v1", "dev", svc._label(MID)).glob("*-screening.json"):
        run = json.loads(p.read_text(encoding="utf8"))
        run["sim_version"] = run["sim_version"].rsplit("+", 1)[0]
        p.write_text(json.dumps(run), encoding="utf8")
    with pytest.raises(StudioInvalidError, match="screening mới"):
        svc.submit_final_test(ShelfLocalFinalTestRequest(**req), None)
    assert len(svc._freezes("v1")) == 1


def previous_sim(svc, root):
    """A Final under the current trial rule but the previous simulator revision (policy started from a wrong park)."""
    req = _ready_for_final(svc, root)
    out = svc.submit_final_test(ShelfLocalFinalTestRequest(**req), None)
    _job_row(svc, out.id, "done")
    record(svc, out.id)
    old = lambda v: v.replace(f"+{sl.SIM_REVISION}+", f"+{sl.LEGACY_SIM_REVISION}+")  # noqa: E731
    path = root / "results" / sl.TASK / "v1" / "test" / "freezes.jsonl"
    freeze = {**svc._freezes("v1")[-1]}
    freeze["sim_version"] = old(freeze["sim_version"])
    path.write_text(json.dumps(freeze) + "\n", encoding="utf8")
    for p in [*files(svc).glob("*-final.json"), *svc.runs_dir("v1", "dev", svc._label(MID)).glob("*-screening.json")]:
        run = json.loads(p.read_text(encoding="utf8"))
        run["sim_version"] = old(run["sim_version"])
        if "freeze" in run:
            run["freeze"] = freeze
        p.write_text(json.dumps(run), encoding="utf8")
    return req, out, path


def test_sim_revision_change_allows_one_new_final_and_keeps_history(local):  # noqa: F811 (imported pytest fixture)
    svc, _, root = local
    req, old, path = previous_sim(svc, root)
    before = path.read_bytes()
    ft = svc.final_test("v1", MID)
    assert (e01(ft).k, e01(ft).n, ft.job_id, ft.can_rerun) == (1, 1, old.id, True)
    assert ft.freeze["rerun_reason"] == "rule_changed"  # the UI says "rules updated", never the revision label
    assert path.read_bytes() == before
    with pytest.raises(StudioInvalidError, match="screening mới") as error:  # old-sim screening does not qualify
        svc.submit_final_test(ShelfLocalFinalTestRequest(**req), None)
    assert sl.SIM_REVISION not in str(error.value) and sl.LEGACY_SIM_REVISION not in str(error.value)


def test_historical_final_uses_frozen_ranges_and_original_classification(local, monkeypatch):  # noqa: F811 (imported pytest fixture)
    svc, _, root = local
    _, old, path = legacy(svc, root)
    freeze = svc._freezes("v1")[0]
    freeze["train_ranges"] = {"visual": [40, 60]}
    path.write_text(json.dumps(freeze) + "\n", encoding="utf8")
    record(svc, old.id, visual=80)  # new rule ID; old rule excluded this value
    monkeypatch.setattr(svc, "_train_ranges", lambda _: {"visual": [0, 100]})
    assert e01(svc.final_test("v1", MID)).n == 0
    record(svc, old.id, visual=50)
    assert e01(svc.final_test("v1", MID)).n == 1


def test_frozen_current_final_uses_its_own_ranges_even_if_model_metadata_changes(local, monkeypatch):  # noqa: F811 (imported pytest fixture)
    svc, _, root = local
    req = _ready_for_final(svc, root)
    out = svc.submit_final_test(ShelfLocalFinalTestRequest(**req), None)
    _job_row(svc, out.id, "done")
    record(svc, out.id, visual=12)
    monkeypatch.setattr(svc, "_train_ranges", lambda _: {"visual": [40, 60]})
    assert e01(svc.final_test("v1", MID)).n == 1  # original unknown-range behavior retained


def test_consumed_current_rule_stays_locked_even_if_a_later_empty_freeze_exists(local):  # noqa: F811 (imported pytest fixture)
    svc, _, root = local
    req = _ready_for_final(svc, root)
    out = svc.submit_final_test(ShelfLocalFinalTestRequest(**req), None)
    _job_row(svc, out.id, "failed")
    record(svc, out.id)
    freeze = {**svc._freezes("v1")[0], "job_id": out.id + 100}
    _job_row(svc, freeze["job_id"], "cancelled")
    path = root / "results" / sl.TASK / "v1" / "test" / "freezes.jsonl"
    with path.open("a", encoding="utf8") as f:
        f.write(json.dumps(freeze) + "\n")
    assert not svc.final_test("v1", MID).can_rerun
    with pytest.raises(StudioConflictError):
        svc.submit_final_test(ShelfLocalFinalTestRequest(**req), None)


def test_final_run_on_another_machine_is_linked_by_origin_job_id(local):  # noqa: F811 (imported pytest fixture)
    """Final chạy trên runner ở PC: file đồng bộ về có `origin_job_id`, `job_id` trống, và máy này không có job đó.
    Vẫn phải thấy kết quả (13/12: prod và demo báo "Chưa có trial nào" cho TurboVLA stage2)."""
    svc, _, root = local
    req = _ready_for_final(svc, root)
    out = svc.submit_final_test(ShelfLocalFinalTestRequest(**req), None)
    _job_row(svc, out.id, "succeeded")
    record(svc, out.id)
    for p in files(svc).glob("*-final.json"):
        run = json.loads(p.read_text(encoding="utf8"))
        run.update({"job_id": None, "origin_job_id": out.id, "status": "done", "finished": "2026-12-14T00:12:21"})
        p.write_text(json.dumps(run), encoding="utf8")
    with svc.paths.session() as con:
        con.execute("DELETE FROM job WHERE id=?", (out.id,))
    ft = svc.final_test("v1", MID)
    assert (e01(ft).k, e01(ft).n, ft.job_id, ft.trials) == (1, 1, out.id, 1)
    assert ft.job_status == "succeeded"

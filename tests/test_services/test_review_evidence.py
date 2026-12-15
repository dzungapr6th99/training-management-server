"""Bằng chứng duyệt theo tác vụ (`ReviewEvidenceService`): một luật cho nút Duyệt ở mọi màn và cho POST /reviews/decisions.
Hàng đợi, kho model và cổng 1 là bản giả như test_flow_jobs / test_shelf_local_jobs."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from src.models.shelf_local import ShelfLocalFinalTestRequest
from src.services.review_evidence import ReviewEvidenceService, pooled_outcome
from src.services.shelf_local_jobs import ShelfLocalJobs
from tests.test_services.test_flow_jobs import make, model  # noqa: F401  (fixture `make`)
from tests.test_services.test_shelf_local_jobs import _job_row, _ready_for_final

LOCAL_MODEL = SimpleNamespace(**{**vars(model("act_local", robot="franka_fr3")), "id": "act_local/030000",
                                 "dataset_id": "shelf_local_full_v1"})
MODELS = {
    "act_local/030000": LOCAL_MODEL,
    "act_shelf/015000": SimpleNamespace(**{**vars(model("act_shelf", robot="franka_fr3")), "dataset_id": None}),
    "act_orca/015000": SimpleNamespace(**{**vars(model("act_orca")), "dataset_id": None}),
}


class Gate1:
    def __init__(self, failing=()):
        self.failing = set(failing)

    def check(self, mid):
        st = "fail" if mid in self.failing else "pass"
        return SimpleNamespace(passed=st == "pass",
                               checks=[SimpleNamespace(name="dims_match", status=st, reason="")])


class Desk:
    def __init__(self, verdicts=None):
        self.verdicts = verdicts or {}

    def gate2_verdict(self, mid):
        return self.verdicts.get(mid)


@pytest.fixture
def env(make, tmp_path):  # noqa: F811
    for s in ("shelf_local_sim.py", "shelf_local_eval.py", "shelf_local_pipeline.py"):
        (tmp_path / "scripts" / s).write_text("")
    flow, jobs, root = make(models=MODELS)
    local = ShelfLocalJobs(flow)

    def build(gate1=None, desk=None, checks=None):
        return ReviewEvidenceService(gate1 or Gate1(), desk or Desk(), flow, local, checks)

    return build, flow, local, jobs, root


def stage(ev, key):
    return next(s for s in ev.stages if s.key == key)


def test_unknown_model_is_none(env):
    build, *_ = env
    assert build().evidence("khong-co/000001") is None


def test_local_task_reads_its_own_results_and_final_status(env):
    """Tác vụ lấy hàng và bàn giao: Dev và Final cùng một bộ kịch bản, đọc từ kết quả gộp; Final đang chạy / dừng chặn duyệt."""
    build, _, local, _, root = env
    svc = build()
    ev = svc.evidence("act_local/030000")
    assert ev.task_id == "shelfpicking_local_data" and not ev.can_approve
    assert stage(ev, "noise_dev").status == "missing" and stage(ev, "jetson").status == "not_required"

    req = _ready_for_final(local, root)  # 1 trial thành công ở dev: chưa đủ lần thử → chưa kết luận (không chặn)
    ev = svc.evidence("act_local/030000")
    dev = stage(ev, "noise_dev")
    assert dev.status == "warn" and not dev.blocks and dev.benchmark == "v1"
    assert dev.href == "/validate/noise-dev?version=v1&model=act_local/030000&thr=0.8"
    assert stage(ev, "final").status == "missing" and stage(ev, "final").blocks

    first = local.submit_final_test(ShelfLocalFinalTestRequest(**req), None)
    _job_row(local, first.id, "running")
    ev = svc.evidence("act_local/030000")
    fin = stage(ev, "final")
    assert (fin.status, fin.job_id, fin.benchmark) == ("running", first.id, "v1") and fin.blocks
    assert any(b.startswith("4. Final Test: Đang chạy") for b in ev.blockers)

    _job_row(local, first.id, "cancelled")
    fin = stage(svc.evidence("act_local/030000"), "final")
    assert fin.status == "stopped" and "chạy lại được" in fin.summary


def test_shelf_pairs_dev_and_final_on_the_same_benchmark(env):
    """Lấy hàng từ kệ: v2 mới có Dev, v1 có cả Dev và Final → bằng chứng là cặp của v1, không phải Dev v2 + Final v1."""
    build, flow, *_ = env

    def summary(bench, split, outcome):
        return SimpleNamespace(benchmark=bench, split=split, outcome=outcome, passed=3, supported=4, overall_rate=0.9)

    flow.shelf_evals = lambda mid, thr: [summary("v1", "dev", "pass"), summary("v1", "test", "pass"),
                                         summary("v2", "dev", "fail")]
    ev = build().evidence("act_shelf/015000")
    assert ev.task_id == "franka_shelf_pick" and ev.benchmark == "v1"
    assert stage(ev, "noise_dev").status == "pass" and stage(ev, "final").status == "pass"
    assert ev.can_approve and ev.blockers == []

    flow.shelf_evals = lambda mid, thr: [summary("v1", "dev", "pass"), summary("v2", "dev", "pass")]
    ev = build().evidence("act_shelf/015000")
    assert ev.benchmark == "v2" and stage(ev, "final").status == "missing" and not ev.can_approve


def test_orca_needs_jetson_for_act_and_has_no_final(env):
    build, *_ = env
    ev = build().evidence("act_orca/015000")
    assert stage(ev, "final").status == "not_required" and not stage(ev, "final").blocks
    assert stage(ev, "jetson").status == "missing" and stage(ev, "jetson").blocks
    assert build(desk=Desk({"act_orca/015000": "pass"})).evidence("act_orca/015000").can_approve
    failed = build(desk=Desk({"act_orca/015000": "fail"})).evidence("act_orca/015000")
    assert stage(failed, "jetson").blocks and not failed.can_approve


def test_static_check_failure_blocks_every_task(env):
    build, *_ = env
    ev = build(gate1=Gate1(failing={"act_orca/015000"}), desk=Desk({"act_orca/015000": "pass"})).evidence(
        "act_orca/015000")
    assert stage(ev, "static").status == "fail" and ev.blockers[0].startswith("1. Static Check")


def test_evaluated_models_include_local_runs_and_active_jobs(env):
    build, _, local, _, root = env
    _ready_for_final(local, root)
    assert "act_local/030000" in build().evaluated_models()


def test_pooled_outcome_rules():
    assert pooled_outcome([]) is None
    assert pooled_outcome([{"suite": "E01", "k": 20, "n": 20, "state": "strong"}])[0] == "pass"
    assert pooled_outcome([{"suite": "E01", "k": 2, "n": 3, "state": "needs_more"}])[0] == "warn"
    out = pooled_outcome([{"suite": "E01", "k": 20, "n": 20, "state": "strong"},
                          {"suite": "E07", "k": 5, "n": 20, "state": "weak"}])
    assert out[0] == "fail" and "Ánh sáng, bề ngoài vật" in out[1] and "E07" not in out[1]
    # dừng sớm ở E01 (cận trên Wilson < ngưỡng): Không đạt, dù suite gộp còn "incomplete"
    out = pooled_outcome([{"suite": "E01", "k": 1, "n": 10, "state": "incomplete"}],
                         [{"suite": "E01", "k": 1, "n": 10, "upper": 0.4}])
    assert out[0] == "fail" and "dừng sớm: Cảnh chuẩn 1/10" in out[1]


def test_out_of_range_part_only_warns():
    """spec 009: phần OOD / vùng giữ lại chỉ thêm một dòng cảnh báo, không đổi trạng thái và không chặn."""
    from src.services.review_evidence import out_warning

    assert out_warning(None, "OOD") is None
    assert out_warning({"state": "strong", "weak": [], "open": [], "k": 20, "n": 20}, "OOD") is None
    assert out_warning({"state": "weak", "weak": ["E07"], "open": [], "k": 3, "n": 20}, "OOD") == \
        "OOD: không đạt ở Ánh sáng, bề ngoài vật · 3/20 trial"
    assert "cảnh báo" in out_warning({"state": "needs_more", "weak": [], "open": ["E08"], "k": 15, "n": 20}, "OOD")


def test_jetson_is_required_for_turbovla_on_the_shelf_task_when_a_jetson_exists(make, tmp_path):  # noqa: F811
    """Jetson Check của tác vụ lấy hàng và bàn giao xuất được TurboVLA (exporter riêng), nên luật duyệt đòi nó như ACT."""
    from tests.test_services.test_flow_jobs import JETSON

    for s in ("shelf_local_sim.py", "shelf_local_eval.py", "shelf_local_pipeline.py"):
        (tmp_path / "scripts" / s).write_text("")
    turbo = SimpleNamespace(**{**vars(model("turbo_local", robot="franka_fr3", mtype="turbovla")),
                               "id": "turbo_local/015000", "dataset_id": "shelf_local_full_v1"})
    flow, *_ = make(models={"turbo_local/015000": turbo}, device=JETSON)
    ev = ReviewEvidenceService(Gate1(), Desk(), flow, ShelfLocalJobs(flow)).evidence("turbo_local/015000")
    assert ev.task_id == "shelfpicking_local_data"
    assert stage(ev, "jetson").status == "missing" and stage(ev, "jetson").blocks
    flow, *_ = make(models={"turbo_local/015000": turbo})  # máy không có Jetson: không áp dụng, không chặn
    ev = ReviewEvidenceService(Gate1(), Desk(), flow, ShelfLocalJobs(flow)).evidence("turbo_local/015000")
    assert stage(ev, "jetson").status == "not_required" and "chưa cấu hình Jetson" in stage(ev, "jetson").summary


def test_hf_checkpoint_without_lab_dataset_uses_the_import_task():
    """Checkpoint nhập từ HF, lab không có dataset train: lấy tác vụ người nhập đã chọn, không đoán theo robot."""
    svc = ReviewEvidenceService(None, None, SimpleNamespace(repository=None),
                                hf_task_of={"hf_ckpt/020000": "shelfpicking_local_data"}.get)
    franka = SimpleNamespace(id="hf_ckpt/020000", dataset_id=None, robot_id="franka_fr3")
    assert svc.task_of(franka) == "shelfpicking_local_data"
    # không có bản ghi nhập: giữ cách cũ (Franka → tác vụ kệ)
    other = SimpleNamespace(id="local_run/010000", dataset_id=None, robot_id="franka_fr3")
    assert svc.task_of(other) == ReviewEvidenceService(None, None, None).task_of(other)

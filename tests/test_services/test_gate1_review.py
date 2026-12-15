"""Cổng 1 trên metadata và hàng chờ / quyết định duyệt (roadmap D3, D4) trên `studio.db` mẫu.

`studio.db` mẫu (`scripts/seed_studio_db.py`) có đủ ca: ckpt-15 / ckpt-18 đạt, ckpt-12 cảnh báo (dataset đã thay),
ckpt-22 không đạt (camera lệch robot).
"""

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest

from src.models.review import ReviewDecisionRequest
from src.models.training import StudioActionError
from src.services.gate1_service import MetadataGate1Checker
from src.services.review_service import ReviewDeskService, SqliteReviewStore
from src.services.studio_db import StudioPaths
from src.services.studio_metadata import SqliteStudioMetadata

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture()
def studio(tmp_path):
    spec = importlib.util.spec_from_file_location("seed_studio_db", ROOT / "scripts" / "seed_studio_db.py")
    seed = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(seed)
    seed.seed(tmp_path / "studio.db")
    # Gộp dev 17/11: đọc metadata qua `SqliteStudioMetadata` trên DB riêng (`StudioPaths`) của nền nhánh 001.
    repo = SqliteStudioMetadata(StudioPaths(db=tmp_path / "studio.db"))
    checker = MetadataGate1Checker(repo, clock=lambda: "2026-11-16T20:00:00")
    desk = ReviewDeskService(
        SqliteReviewStore(tmp_path / "review.db"), checker, repo, clock=lambda: "2026-11-16T20:05:00"
    )
    return repo, checker, desk


def _status(result, name):
    return next(c for c in result.checks if c.name == name).status


def test_gate1_passes_good_checkpoint(studio):
    _, checker, _ = studio
    result = checker.check("run-0715/ckpt-15")
    assert result.passed and result.ran_at == "2026-11-16T20:00:00"
    assert _status(result, "dataset_stats") == "pass"
    assert _status(result, "dims_match") == "pass"
    assert _status(result, "cameras_match") == "pass"
    # Kiểm tra cần script: bỏ qua, có lý do và bước nên làm, không giả vờ đạt.
    pending = [c for c in result.checks if c.name in ("joint_convention", "deploy_build")]
    assert all(c.status == "skip" and c.reason and c.next_step for c in pending)


def test_gate1_fails_camera_mismatch_and_warns_superseded_dataset(studio):
    _, checker, _ = studio
    bad = checker.check("run-0702/ckpt-22")
    assert not bad.passed
    camera = next(c for c in bad.checks if c.name == "cameras_match")
    assert camera.status == "fail" and "camera1" in camera.reason and camera.next_step
    warned = checker.check("run-0714/ckpt-12")
    assert warned.passed and _status(warned, "dataset_current") == "warn"


def test_gate1_checkpoint_trained_outside_lab_skips_dataset_stats(studio, tmp_path):
    """Checkpoint nhập từ Hugging Face, train trên dữ liệu lab không có: không gắn dataset thì không fail cổng 1."""
    import sqlite3

    _, checker, _ = studio
    with sqlite3.connect(tmp_path / "studio.db") as con:
        con.execute("UPDATE model SET dataset_id=NULL WHERE id=?", ("run-0715/ckpt-15",))
    result = checker.check("run-0715/ckpt-15")
    assert result.passed
    stats = next(c for c in result.checks if c.name == "dataset_stats")
    assert stats.status == "skip" and "ngoài lab" in stats.reason


def test_gate1_robot_from_registry_when_machine_has_no_design_folder(studio, tmp_path):
    """DB-first: máy không có design/ của robot (chỉ kéo dữ liệu từ Neon) vẫn kiểm được số chiều từ registry."""
    import sqlite3

    _, checker, _ = studio
    with sqlite3.connect(tmp_path / "studio.db") as con:
        con.execute("UPDATE model SET robot_id='franka_fr3', state_dim=8, action_dim=8, cameras=? WHERE id=?",
                    ('["front", "wrist"]', "run-0715/ckpt-15"))
        con.execute("DELETE FROM robot WHERE id='franka_fr3'")
    result = checker.check("run-0715/ckpt-15")
    assert _status(result, "dims_match") == "pass" and _status(result, "robot_assets") == "warn"


def test_gate1_unknown_model_is_none(studio):
    _, checker, _ = studio
    assert checker.check("nope") is None


def test_every_check_explains_itself(studio):
    _, checker, _ = studio
    for model_id in ("run-0715/ckpt-15", "run-0702/ckpt-22", "run-0714/ckpt-12"):
        for c in checker.check(model_id).checks:
            assert c.reason
            if c.status in ("fail", "warn"):
                assert c.next_step


def test_queue_lists_undecided_first_with_counts(studio):
    _, _, desk = studio
    queue = desk.queue()
    assert {i.model_id for i in queue} == {
        "run-0715/ckpt-15",
        "run-0715/ckpt-18",
        "run-0714/ckpt-12",
        "run-0702/ckpt-22",
    }
    bad = next(i for i in queue if i.model_id == "run-0702/ckpt-22")
    assert not bad.gate1_passed and bad.gate1_failed == 1
    assert bad.gate1_status == "fail" and bad.gate2_verdict is None
    desk.decide(ReviewDecisionRequest(model_id="run-0714/ckpt-12", decision="reject", reason="cũ", reviewer="Long"), "reviewer")
    queue = desk.queue()
    assert queue[-1].model_id == "run-0714/ckpt-12" and queue[-1].latest.decision == "reject"


def test_only_reviewer_can_decide(studio):
    _, _, desk = studio
    request = ReviewDecisionRequest(model_id="run-0715/ckpt-15", decision="approve", reviewer="Khoa")
    for role in (None, "engineer", ""):
        with pytest.raises(StudioActionError) as err:
            desk.decide(request, role)
        assert err.value.status_code == 403
    assert desk.history("run-0715/ckpt-15") == []


def test_failed_gate1_cannot_be_approved_but_can_be_overridden_with_reason(studio):
    _, _, desk = studio
    with pytest.raises(StudioActionError) as err:
        desk.decide(ReviewDecisionRequest(model_id="run-0702/ckpt-22", decision="approve", reviewer="Long"), "reviewer")
    assert err.value.status_code == 409
    saved = desk.decide(
        ReviewDecisionRequest(
            model_id="run-0702/ckpt-22",
            decision="override",
            reason="  camera 2, 3 hỏng, thử một camera  ",
            reviewer="Long",
        ),
        "Reviewer",
    )
    assert saved.decision == "override" and saved.reason == "camera 2, 3 hỏng, thử một camera"
    assert saved.gate1_passed is False and saved.at == "2026-11-16T20:05:00"


def test_history_newest_first_and_unknown_model_404(studio):
    _, _, desk = studio
    desk.decide(
        ReviewDecisionRequest(model_id="run-0714/ckpt-12", decision="reject", reason="dataset cũ", reviewer="A"),
        "reviewer",
    )
    desk.decide(
        ReviewDecisionRequest(model_id="run-0714/ckpt-12", decision="override", reason="đã kiểm tay", reviewer="B"),
        "reviewer",
    )
    assert [d.reviewer for d in desk.history("run-0714/ckpt-12")] == ["B", "A"]
    with pytest.raises(StudioActionError) as err:
        desk.decide(ReviewDecisionRequest(model_id="nope", decision="approve", reviewer="A"), "reviewer")
    assert err.value.status_code == 404


@pytest.mark.parametrize("decision", ["reject", "override"])
def test_reason_required_for_reject_and_override(decision):
    with pytest.raises(ValueError):
        ReviewDecisionRequest(model_id="m", decision=decision, reason="   ", reviewer="A")


def test_incomplete_gate1_needs_override_with_reason(studio):
    """Còn kiểm tra chưa chạy (skip), không cảnh báo: thanh tiến trình ghi "chưa kiểm đủ", nên không Đồng ý thẳng (#47)."""
    _, _, desk = studio
    item = next(i for i in desk.queue() if i.model_id == "run-0715/ckpt-15")
    assert item.gate1_passed and item.gate1_status == "incomplete"
    with pytest.raises(StudioActionError) as err:
        desk.decide(ReviewDecisionRequest(model_id="run-0715/ckpt-15", decision="approve", reviewer="Long"), "reviewer")
    assert err.value.status_code == 409 and "chưa kiểm đủ" in err.value.detail
    saved = desk.decide(
        ReviewDecisionRequest(model_id="run-0715/ckpt-15", decision="override", reason="đã build tay", reviewer="Long"),
        "reviewer",
    )
    assert saved.decision == "override"


class _Gate2:
    def __init__(self, verdicts: dict[str, list[str]]):
        self.verdicts = verdicts

    def list_runs(self, model_id=None):
        return [SimpleNamespace(verdict=v) for v in self.verdicts.get(model_id, [])]


def test_failed_gate2_only_reject(studio):
    """FR11: lượt cổng 2 mới nhất không đạt thì không được cho lên robot, Vượt cảnh báo cũng không; chỉ Từ chối."""
    _, _, desk = studio
    desk.gate2 = _Gate2({"run-0714/ckpt-12": ["fail", "pass"], "run-0715/ckpt-18": ["pass", "fail"]})
    queue = {i.model_id: i for i in desk.queue()}
    assert queue["run-0714/ckpt-12"].gate2_verdict == "fail" and queue["run-0715/ckpt-18"].gate2_verdict == "pass"
    for decision, reason in (("approve", None), ("override", "thử trên robot")):
        with pytest.raises(StudioActionError) as err:
            desk.decide(
                ReviewDecisionRequest(model_id="run-0714/ckpt-12", decision=decision, reason=reason, reviewer="Long"),
                "reviewer",
            )
        assert err.value.status_code == 409 and "không được cho lên robot" in err.value.detail
    rejected = desk.decide(
        ReviewDecisionRequest(model_id="run-0714/ckpt-12", decision="reject", reason="cổng 2 0/50", reviewer="Long"),
        "reviewer",
    )
    assert rejected.decision == "reject"
    # Lượt mới nhất đạt thì lượt cũ không đạt không chặn (ckpt-18 còn kiểm tra chưa chạy nên đi bằng Vượt cảnh báo).
    ok = desk.decide(
        ReviewDecisionRequest(model_id="run-0715/ckpt-18", decision="override", reason="đã build tay", reviewer="Long"),
        "reviewer",
    )
    assert ok.decision == "override"

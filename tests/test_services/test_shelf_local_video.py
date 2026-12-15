"""Video eval lấy mẫu: luật giữ video (shelf_local_video.py, không cần Isaac / ffmpeg), hạn mức truyền từ backend qua các lượt
cùng khóa gộp, danh sách và file chỉ đọc theo index; P02 không chạy trên dev; bộ chạy tư thế vật được tick thêm."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

from src.models.shelf_local import ShelfLocalExtendRequest, ShelfLocalScreeningRequest
from src.models.training import StudioInvalidError
from src.services import shelf_local_jobs as slj
from tests.test_services.test_flow_jobs import make  # noqa: F401  (fixture `make`)
from tests.test_services.test_shelf_local_jobs import local, write_bench  # noqa: F401  (fixture `local`)

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "apps" / "Training-Management-Server" / "scripts"))
import shelf_local_video as lv  # noqa: E402

FAIL = {"success": False, "fc": {"FC02": True, "FC04": True}}
OK = {"success": True, "fc": {}}


def test_quota_keeps_samples_per_class_and_always_harm():
    q = lv.MediaQuota()
    assert lv.primary_class(FAIL) == "FC02" and lv.primary_class(OK) == "success"
    assert lv.primary_class({"success": False, "fc": {}}) == "other"
    for _ in range(lv.PER_CLASS):
        assert q.decide("E01", FAIL)[0]
        q.kept("E01", FAIL)
    assert q.decide("E01", FAIL) == (False, "FC02: 2 kept already")
    assert q.decide("E07", FAIL)[0]  # other suite: its own quota
    assert q.decide("E01", OK)[0]
    q.kept("E01", OK)
    assert not q.decide("E01", OK)[0]
    assert q.decide("E01", {**FAIL, "dragged": ["soup can"]}) == (True, "dragged")  # harm: always kept
    assert q.decide("E01", {**FAIL, "park_shift_cm": 1.5}) == (True, "park disturbed")


def test_quota_load_adds_this_runs_index_to_earlier_counts(tmp_path):
    quota = tmp_path / "q.json"
    quota.write_text(json.dumps({"counts": {"E01|FC02": 1}}))
    (tmp_path / "index.jsonl").write_text(json.dumps({"suite": "E01", "class": "FC02", "video": "a.mp4"}) + "\n"
                                          + json.dumps({"suite": "E01", "class": "FC02", "video": None}) + "\n")
    q = lv.MediaQuota.load(quota, tmp_path)
    assert q.counts == {"E01|FC02": 2} and not q.decide("E01", FAIL)[0]


def test_frame_layout_and_files_without_ffmpeg(tmp_path, monkeypatch):
    pytest.importorskip("PIL")  # the sim's python has Pillow; the backend's does not need it
    monkeypatch.setattr(lv.shutil, "which", lambda name: None)
    frame = lv.compose([np.zeros((480, 640, 3), np.uint8)] * 2, ["[MODEL] t 1.0 s", "pick the cốc", "E01"], "MODEL")
    assert frame.shape == (lv.CAM_H + lv.BAND_H, 2 * lv.CAM_W, 3)
    assert lv.ascii_text("cốc") == "c?c"
    v = lv.TrialVideo(tmp_path / "E01_E01-dev-1", ["pick", "E01"])
    for i in range(25):
        v.add([np.full((480, 640, 3), i, np.uint8)] * 2, "BT: to the bin" if i < 10 else "MODEL", i / 10, 0.04)
    out = v.close(keep=True)
    assert out["video"] is None and out["thumb"] == "E01_E01-dev-1.jpg" and out["frames"] == 25  # no ffmpeg: no video
    assert (tmp_path / "E01_E01-dev-1.jpg").is_file()


# ------------------------------------------------------------------------------------------------ backend
def _cmd(jobs, i=-1):
    return jobs.jobs[i]["cmd"]


def test_screening_passes_media_quota_from_earlier_runs_and_lists_files(local):  # noqa: F811
    svc, jobs, root = local
    write_bench(root)
    svc.submit_screening(ShelfLocalScreeningRequest(version="v1", model_id="act_local/030000", suites=["E01"],
                                                    trials_per_suite=2))
    cmd = _cmd(jobs)
    media_dir = Path(cmd[cmd.index("--media-dir") + 1])
    assert cmd[cmd.index("--media-label") + 1] == svc._label("act_local/030000")
    assert json.loads(Path(cmd[cmd.index("--media-quota") + 1]).read_text()) == {"counts": {}}
    run_id = media_dir.name
    media_dir.mkdir(parents=True)
    (media_dir / "E01_E01-dev-0.mp4").write_bytes(b"mp4")
    (media_dir / "E01_E01-dev-0.jpg").write_bytes(b"jpg")
    (media_dir / "secret.mp4").write_bytes(b"x")  # not in the index: never served
    (media_dir / "index.jsonl").write_text(json.dumps({
        "run_id": run_id, "scenario": "E01-dev-0", "suite": "E01", "target": "soup can", "success": False,
        "class": "FC02", "stage": "handoff", "reason": "sample FC02", "video": "E01_E01-dev-0.mp4",
        "thumb": "E01_E01-dev-0.jpg"}) + "\n")
    m = svc.media("v1", "dev", "act_local/030000")
    assert m.videos == 1 and m.items[0].cls == "FC02" and m.items[0].video == "E01_E01-dev-0.mp4"
    assert m.per_class == slj.MEDIA_PER_CLASS
    assert svc.media_file("v1", "dev", "act_local/030000", run_id, "E01_E01-dev-0.mp4").read_bytes() == b"mp4"
    for bad in ("secret.mp4", "../index.jsonl", "E01_E01-dev-0.txt"):
        with pytest.raises(LookupError):
            svc.media_file("v1", "dev", "act_local/030000", run_id, bad)
    with pytest.raises(LookupError):
        svc.media_file("v1", "dev", "act_local/030000", "no-such-run", "E01_E01-dev-0.mp4")
    # the next run of the same merge key gets the counts of the videos kept so far
    svc.submit_extend(ShelfLocalExtendRequest(version="v1", model_id="act_local/030000", suites={"E01": 1}))
    cmd = _cmd(jobs)
    assert json.loads(Path(cmd[cmd.index("--media-quota") + 1]).read_text()) == {"counts": {"E01|FC02": 1}}


def test_video_can_be_switched_off(local, monkeypatch):  # noqa: F811
    svc, jobs, root = local
    write_bench(root)
    monkeypatch.setenv("STUDIO_SHELF_VIDEO", "0")
    svc.submit_screening(ShelfLocalScreeningRequest(version="v1", model_id="act_local/030000", suites=["E01"]))
    assert "--media-dir" not in _cmd(jobs)


def test_pose_suites_are_opt_in_and_p02_is_final_only(local):  # noqa: F811
    svc, jobs, root = local
    write_bench(root)
    svc.submit_screening(ShelfLocalScreeningRequest(version="v1", model_id="act_local/030000", suites=[]))
    assert "P01" not in _cmd(jobs)[_cmd(jobs).index("--suites") + 1]  # not chosen = not run
    svc.submit_screening(ShelfLocalScreeningRequest(version="v1", model_id="act_local/030000", suites=["E01", "P01"],
                                                    trials_per_suite=2))
    assert _cmd(jobs)[_cmd(jobs).index("--suites") + 1] == "E01:2,P01:2"
    with pytest.raises(StudioInvalidError, match="P02"):
        svc.submit_screening(ShelfLocalScreeningRequest(version="v1", model_id="act_local/030000", suites=["P02"]))

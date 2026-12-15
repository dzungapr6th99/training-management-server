"""Episode, chuỗi state / action và video (US1, tasks T017)."""

import sqlite3

import pytest

from src.services.studio_episodes import StudioEpisodes


@pytest.fixture
def eps(studio):
    return StudioEpisodes(studio.paths)


def test_list_paging_and_search(eps):
    page = eps.list_episodes("yellowarm_pallet_l1", 0, 50, None)
    assert page.total == 3 and [e.episode for e in page.episodes] == [0, 1, 2]
    assert page.episodes[0].seconds == 0.4  # 4 frame / 10 fps
    assert [e.episode for e in eps.list_episodes("yellowarm_pallet_l1", 1, 1, None).episodes] == [1]
    assert [e.episode for e in eps.list_episodes("yellowarm_pallet_l1", 0, 50, "BLUE").episodes] == [1]
    assert [e.episode for e in eps.list_episodes("yellowarm_pallet_l1", 0, 50, "2").episodes] == [2]
    assert eps.list_episodes("nope", 0, 50, None) is None


def test_detail_videos_and_data_flag(eps):
    d = eps.episode_detail("yellowarm_pallet_l1", 1)
    assert set(d.videos) == {"camera1", "camera2"}
    v = d.videos["camera1"]
    assert (v.from_, v.to) == (0.4, 0.7) and v.available and v.url == "/api/media/yellowarm_pallet_l1/camera1/0/0"
    assert d.model_dump(by_alias=True)["videos"]["camera1"]["from"] == 0.4
    assert d.has_data is True
    assert eps.episode_detail("dual_orca_pick_v1", 0).has_data is False  # chỉ có metadata
    assert eps.episode_detail("yellowarm_pallet_l1", 9) is None


def test_series_reads_one_episode(eps):
    s = eps.series("yellowarm_pallet_l1", 2)
    assert s.frames == [0, 1, 2, 3, 4] and len(s.state[0]) == 16
    assert eps.series("dual_orca_pick_v1", 0) is None  # không có data/
    assert eps.series("yellowarm_pallet_l1", 7) is None


def test_video_path_checks_camera(eps):
    assert eps.video_path("yellowarm_pallet_l1", "camera1", 0, 0).name == "file-000.mp4"
    assert eps.video_path("yellowarm_pallet_l1", "camera9", 0, 0) is None  # không thuộc dataset
    assert eps.video_path("yellowarm_pallet_l1", "camera1", 0, 3) is None  # file không có
    assert eps.video_path("nope", "camera1", 0, 0) is None


def test_dataset_path_outside_data_root_is_refused(studio, tmp_path):
    """FR-011: đường dẫn dataset trong DB trỏ ra ngoài mốc gốc dữ liệu → không đọc, không phục vụ."""
    outside = tmp_path / "outside"
    (outside / "videos" / "observation.images.camera1" / "chunk-000").mkdir(parents=True)
    (outside / "videos" / "observation.images.camera1" / "chunk-000" / "file-000.mp4").write_bytes(b"x")
    con = sqlite3.connect(studio.db)
    con.execute("UPDATE dataset SET path='../../outside' WHERE id='yellowarm_pallet_l1'")
    con.commit()
    con.close()
    eps = StudioEpisodes(studio.paths)
    assert eps.video_path("yellowarm_pallet_l1", "camera1", 0, 0) is None
    assert eps.list_episodes("yellowarm_pallet_l1", 0, 50, None) is None

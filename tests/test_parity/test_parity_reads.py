"""Đối chiếu 22 endpoint đọc giữa backend cũ và backend mới (spec SC-002, Phụ lục A #1–22; tasks T019).

Hai bản chạy trên hai bản sao của cùng một DB do indexer bản cũ dựng từ cây mẫu (có cả hàng người dùng: gán, lịch
sử, robot / model chỉnh tay, job). Ngoại lệ duy nhất: field vận hành `root`, `indexed_at`, `seconds` (plan.md).
"""

import pytest

from tests.test_parity.conftest import assert_same

pytestmark = pytest.mark.parity

READ_URLS = [
    # 1 health, 2 overview
    "/api/health",
    "/api/overview",
    # 3 robots, 4 design dirs, 5 robot detail
    "/api/robots",
    "/api/robots?include_hidden=true",
    "/api/design/dirs",
    "/api/robots/humanoid_yellowarm",
    "/api/robots/yellowarm_orca_dual",
    "/api/robots/my_arm",
    "/api/robots/openarm",
    "/api/robots/nope",
    # 6 tasks, 7–8 datasets
    "/api/tasks",
    "/api/datasets",
    "/api/datasets?robot=humanoid_yellowarm&include_old=false",
    "/api/datasets/yellowarm_pallet_l1",
    "/api/datasets/nope",
    # 9–11 runs
    "/api/runs",
    "/api/runs/smolvla_pallet_l1",
    "/api/runs/nope",
    "/api/runs/smolvla_pallet_l1/loss",
    "/api/runs/nope/loss",
    # 12–13 models
    "/api/models",
    "/api/models?only_final=true",
    "/api/models?include_hidden=true&robot=humanoid_yellowarm",
    "/api/model-detail?id=smolvla_pallet_l1/000200",
    "/api/model-detail?id=smolvla_pallet_l1/000100",
    "/api/model-detail?id=custom/ban-dang-ky",
    "/api/model-detail?id=nope",
    "/api/model-detail",
    # 14–15 evals
    "/api/evals",
    "/api/evals?kind=expert",
    "/api/evals?level=1&split=train",
    "/api/eval/compare",
    "/api/eval/compare?level=1",
    "/api/eval/compare?task=dual_orca_pick",
    # 16–19 episodes, media
    "/api/datasets/yellowarm_pallet_l1/episodes",
    "/api/datasets/yellowarm_pallet_l1/episodes?q=blue",
    "/api/datasets/yellowarm_pallet_l1/episodes?q=2",
    "/api/datasets/yellowarm_pallet_l1/episodes?offset=1&limit=1",
    "/api/datasets/yellowarm_pallet_l1/episodes?limit=201",
    "/api/datasets/nope/episodes",
    "/api/datasets/yellowarm_pallet_l1/episodes/1",
    "/api/datasets/yellowarm_pallet_l1/episodes/9",
    "/api/datasets/dual_orca_pick_v1/episodes/0",
    "/api/datasets/yellowarm_pallet_l1/episodes/2/series",
    "/api/datasets/dual_orca_pick_v1/episodes/0/series",
    "/api/media/yellowarm_pallet_l1/camera1/0/0",
    "/api/media/yellowarm_pallet_l1/cameraX/0/0",
    "/api/media/yellowarm_pallet_l1/camera1/0/7",
    # 20–22 jobs
    "/api/jobs",
    "/api/jobs/1",
    "/api/jobs/2",
    "/api/jobs/99",
    "/api/jobs/1/log",
    "/api/jobs/1/log?tail=2",
    "/api/jobs/1/log?tail=501",
    "/api/jobs/99/log",
]


@pytest.mark.parametrize("url", READ_URLS)
async def test_read_endpoint_matches_old_backend(pair, url):
    old, new = await pair.old.get(url), await pair.new.get(url)
    assert_same(old, new)


async def test_sample_data_is_not_trivial(pair):
    """Phép so chỉ có nghĩa khi dữ liệu mẫu thật sự có hàng ở mỗi nhóm."""
    overview = (await pair.new.get("/api/overview")).json()
    assert overview["counts"]["dataset"] == 3 and overview["counts"]["eval_run"] == 4
    assert len((await pair.new.get("/api/jobs")).json()) == 2
    robot = (await pair.new.get("/api/robots/humanoid_yellowarm")).json()
    assert robot["assignment"] and robot["history"] and robot["models"]
    assert (await pair.new.get("/api/robots/my_arm")).status_code == 200
    assert (await pair.new.get("/api/media/yellowarm_pallet_l1/camera1/0/0")).status_code == 200
    assert len((await pair.new.get("/api/runs/smolvla_pallet_l1/loss")).json()["points"]) == 6

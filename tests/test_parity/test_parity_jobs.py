"""Đối chiếu `POST /api/jobs/train` giữa backend cũ và backend mới (spec SC-002, tasks T040).

Chỉ các ca bị từ chối (400 / 409 / 422) và hủy job không tồn tại: không ca nào ghi job hay chạy tiến trình. Mỗi bản dùng
DB riêng (bản sao cùng một DB gốc, có sẵn job `queued` "run_cho") và cây dữ liệu mẫu riêng. Ngoại lệ duy nhất là
FR-007a.2 (thiếu Python train): so status 400 + `detail` là chuỗi, câu mới phải nói STUDIO_TRAIN_PYTHON.

Từ 4d75bc0, route chỉ nhận `target` "runner" / "colab": job giao cho GPU Runner, không train trên máy chạy backend. Vì vậy
hai kiểm chỉ của train local không còn ở route: thiếu Python train trên máy này (FR-007a.2) không chặn, và thiếu base
SmolVLA không chặn (runner tự tải `smolvla_base`). Ca thiếu base SmolVLA bỏ khỏi danh sách từ chối; FR-007a.2 kiểm ở
`tests/test_services/test_studio_jobs.py::test_missing_train_python_fr_007a_2` (train local).

Từ PR #83 (Dũng), `POST /api/jobs/train` của bản cũ là API khác: train theo file config (ACT cần STUDIO_ACT_REPO,
thêm pi0 / pi05 / GR00T), `run_name` không bắt buộc, thứ tự kiểm khác. Các ca từ chối vì thế so với câu trả lời của bản cũ
TRƯỚC PR #83 (bản mới giữ nguyên văn), chốt trong `REJECTED_ANSWERS`; hủy job vẫn so trực tiếp với bản cũ.
"""

from collections.abc import AsyncIterator
from dataclasses import dataclass
from pathlib import Path

import pytest
import pytest_asyncio
from httpx import ASGITransport, AsyncClient

from src.main import app as new_app
from src.main import wire_training
from src.services.studio_jobs import NO_TRAIN_ENV
from tests.studio_sample import copy_db, index_with_old_backend, make_sample_tree, old_backend
from tests.test_parity.test_parity_writes import USER_TABLES, dump

pytestmark = pytest.mark.parity

OK = {"dataset_id": "yellowarm_pallet_l1", "model_type": "act", "steps": 100, "batch_size": 8, "run_name": "run_new"}

REJECTED = [
    {**OK, "dataset_id": "nope"},
    {**OK, "dataset_id": "dual_orca_pick_v1"},  # chỉ có metadata
    {**OK, "dataset_id": "yellowarm_pallet_l1_dropframes"},  # superseded
    {**OK, "model_type": "diffusion"},
    {**OK, "run_name": "ab"},
    {**OK, "run_name": "-abc"},
    {**OK, "run_name": "smolvla_pallet_l1"},  # outputs/<run> đã có
    {**OK, "steps": 0},
    {**OK, "steps": 200001},
    {**OK, "batch_size": 0},
    {**OK, "batch_size": 65},
    {**OK, "run_name": "run_cho"},  # 409: job queued sẵn trong DB
    {"dataset_id": "yellowarm_pallet_l1"},  # 422 thiếu run_name
    {**OK, "steps": "nhiều"},  # 422
]
EXPECTED_STATUS = [400] * 11 + [409, 422, 422]
# Câu trả lời của bản cũ trước PR #83 khi có Python train (ca kiểm dữ liệu và 422 kiểm riêng): None = không so câu.
STEPS_BATCH = "steps phải 1–200000 và batch_size 1–64"
REJECTED_ANSWERS = [
    "dataset 'nope' không tồn tại",
    None,  # kiểm dữ liệu (FR-007b)
    None,  # kiểm dữ liệu (FR-007b)
    "model_type hiện chỉ hỗ trợ 'act', 'smolvla' và 'turbovla'",  # bản cũ: chỉ 'act' và 'smolvla' (bản mới thêm TurboVLA)
    "tên run phải gồm chữ/số/_/- (3–60 ký tự)",
    "tên run phải gồm chữ/số/_/- (3–60 ký tự)",
    "outputs/smolvla_pallet_l1 đã tồn tại; chọn tên khác (app không ghi đè kết quả cũ)",
    STEPS_BATCH,
    STEPS_BATCH,
    STEPS_BATCH,
    STEPS_BATCH,
    "đã có job train 'run_cho' đang chờ/chạy (#2)",
    None,  # 422
    None,  # 422
]


@dataclass
class JobPair:
    old: AsyncClient
    new: AsyncClient
    db_old: Path
    db_new: Path


@pytest_asyncio.fixture(params=[True, False], ids=["co_python_train", "thieu_python_train"])
async def job_pair(request, monkeypatch, tmp_path) -> AsyncIterator[JobPair]:
    tree_old = make_sample_tree(tmp_path / "tree_old")
    tree_new = make_sample_tree(tmp_path / "tree_new")
    base = index_with_old_backend(monkeypatch, tree_old, tmp_path / "base.db")
    db_old, db_new = copy_db(base, tmp_path / "old.db"), copy_db(base, tmp_path / "new.db")
    py = None
    if request.param:  # cùng một file "Python train" cho cả hai bản (không bao giờ được chạy)
        py = tmp_path / "env" / "python.exe"
        py.parent.mkdir()
        py.write_text("")
    old = old_backend(monkeypatch, tree_old, db_old, train_python=py)
    previous = new_app.state.studio_paths
    wire_training(new_app, tree_new.paths(db_new, train_python=py))
    try:
        async with (
            AsyncClient(transport=ASGITransport(app=old.app), base_url="http://old") as c_old,
            AsyncClient(transport=ASGITransport(app=new_app), base_url="http://new") as c_new,
        ):
            yield JobPair(c_old, c_new, db_old, db_new)
        assert not new_app.state.job_runner.started  # không ca nào khởi động worker / chạy tiến trình
    finally:
        wire_training(new_app, previous)


async def test_rejected_train_requests_match_old_backend(job_pair):
    # FR-007b (theo Khoa, gộp dev 17/11): dataset thiếu thống kê chuẩn hóa bị chặn trước mọi kiểm khác. Cùng status 400
    # như bản cũ, nhưng câu lỗi là của kiểm dữ liệu: khác biệt có chủ đích, so status + dạng câu, không so nguyên văn.
    datasets = (await job_pair.new.get("/api/datasets")).json()
    data_check_fail = {d["id"] for d in datasets if (d.get("data_check") or {}).get("status") == "fail"}
    assert data_check_fail, "dữ liệu mẫu phải có ít nhất một dataset không qua kiểm dữ liệu"
    statuses = []
    for body, answer in zip(REJECTED, REJECTED_ANSWERS, strict=True):
        new = await job_pair.new.post("/api/jobs/train", json=body)
        detail = new.json()["detail"]
        statuses.append(new.status_code)
        if new.status_code == 422:  # lỗi kiểu của FastAPI: danh sách lỗi theo field
            assert isinstance(detail, list) and detail, new.text
        elif new.status_code == 400 and body.get("dataset_id") in data_check_fail:
            assert detail.startswith("Không chạy huấn luyện: kiểm tra dữ liệu không đạt."), new.text
        else:  # có hay thiếu Python train trên máy này: như nhau, job đi GPU Runner
            assert detail == answer, (body, new.text)
            assert detail != NO_TRAIN_ENV
    assert statuses == EXPECTED_STATUS
    # không ghi job, không đổi bảng người dùng (DB của bản cũ là bản sao chưa bị gọi)
    assert dump(job_pair.db_new, USER_TABLES) == dump(job_pair.db_old, USER_TABLES)


async def test_cancel_matches_old_backend(job_pair):
    """Hủy job không có (404), job đã xong (trả trạng thái), job `queued` (#2, ghi `cancelled`): không tiến trình nào."""
    for jid, expected in ((999, (404, {"detail": "job not found"})), (1, (200, {"status": "succeeded"}))):
        old = await job_pair.old.post(f"/api/jobs/{jid}/cancel")
        new = await job_pair.new.post(f"/api/jobs/{jid}/cancel")
        assert (old.status_code, old.json()) == (new.status_code, new.json()) == expected
    old = await job_pair.old.post("/api/jobs/2/cancel")
    new = await job_pair.new.post("/api/jobs/2/cancel")
    assert (old.status_code, old.json()) == (new.status_code, new.json()) == (200, {"status": "cancelled"})
    assert dump(job_pair.db_new, USER_TABLES) == dump(job_pair.db_old, USER_TABLES)  # bỏ cột thời gian `ended`

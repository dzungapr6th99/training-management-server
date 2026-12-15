"""Khung đối chiếu backend cũ / backend mới (spec SC-002, research R7, tasks T014).

- Bản cũ: package `apps/Training-Management-Server/backend/app`, chỉ đọc code; cấu hình trỏ vào cây mẫu + DB A trong
  `tmp_path`. Gọi qua `ASGITransport` KHÔNG chạy startup (không `db.init`, không tự reindex, không luồng job).
- Bản mới: `src.main.app`, gắn lại service qua `wire_training` với DB B (bản sao cùng nội dung DB A).
- Ngoại lệ cố định (plan.md "Bộ đối chiếu"): chỉ các field vận hành `root`, `indexed_at`, `seconds`; hai thông báo
  FR-007a kiểm riêng; field bản cũ thêm sau khi chuyển (OLD_ONLY_FIELDS) được thiếu ở bản mới. Không thêm ngoại lệ khác.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from dataclasses import dataclass

import pytest
import pytest_asyncio
from httpx import ASGITransport, AsyncClient

from src.main import app as new_app
from src.main import wire_training
from src.models.training import EvalRun, TrainRun
from tests.studio_sample import SampleTree, copy_db, index_with_old_backend, make_sample_tree, old_backend

# Field metadata vận hành được phép khác giá trị (vẫn phải có mặt ở cả hai bản).
IGNORED_FIELDS = frozenset({"root", "indexed_at", "seconds"})


def _value(key, value, ignored):
    if key in ignored:
        return "<ignored>"
    if key == "source" and isinstance(value, str):
        # Nguồn robot: bản mới lấy robot từ design/ (054bf18) nên ghi `disk` thay `registry`; khác biệt có chủ đích.
        return value.replace("disk", "registry")
    return normalize(value, ignored)


def normalize(value, ignored: frozenset[str] = IGNORED_FIELDS):
    """Thay giá trị của field bỏ qua bằng dấu giữ chỗ, đổi tên nguồn robot về tên của bản cũ, giữ nguyên cấu trúc."""
    if isinstance(value, dict):
        return {k: _value(k, v, ignored) for k, v in value.items()}
    if isinstance(value, list):
        return [normalize(v, ignored) for v in value]
    return value


# Field bản mới trả THÊM theo frontend của Khoa (gộp dev 17/11, spec FR-001 chốt B, FR-007b): khác biệt có chủ đích.
# Field của bản cũ luôn được so đủ; field thêm ngoài danh sách này làm test fail.
ADDED_FIELDS = frozenset(
    {"in_scope", "n_datasets", "n_models", "assignment", "n_evals", "assigned_to", "data_check"}
    | set(EvalRun.model_fields)  # overview.latest_evals, runs/{run_id}.evals, model-detail.evals: đủ cột eval_run
    | set(TrainRun.model_fields)  # model-detail.run: đủ cột train_run
    | {"split", "seed_first", "seed_last", "randomize"}  # dataset: nguồn gốc từ meta/studio.json (ADR-015)
    | {"updated"}  # robot: lần thêm / sửa trên web (cột "Lần cập nhật cuối")
    | {"capabilities"}  # task: năng lực đánh giá khai báo ở backend, thay cho so task id ở frontend
    | {"val_loss"}  # checkpoint: val loss của job validate (bộ chọn checkpoint)
    | {"best_validation"}  # dataset: val loss thấp nhất của các run đã train trên nó (sao của thẻ ở bộ chọn dataset)
    | {"coverage"}  # dataset: độ phủ của dữ liệu (chi tiết dataset, ef42b86)
    | {"phase_sampling"}  # runs/{run_id}: lấy mẫu theo khâu (spec 009 US2; null khi run không bật)
    | {"features", "sensors"}  # dataset: đầu vào và cảm biến của catalog (training_inputs, nhánh của Dũng 11/12)
    | {"extra_dim", "generators", "inputs", "root_sensors", "sources", "unknown_inputs"}  # model: đầu vào khi train
)


# Field bản cũ có thêm SAU khi chuyển sang bản mới (PR #83 của Dũng, giao diện riêng của bản cũ), bản mới chưa có:
# chỉ được thiếu hẳn ở bản mới; nếu bản mới trả field này thì giá trị phải khớp.
OLD_ONLY_FIELDS = frozenset({"can_resume", "last_checkpoint"})  # job: nút resume job train (POST /api/jobs/{id}/resume)


def drop_old_only(old, new):
    """Bỏ khỏi `old` các field trong OLD_ONLY_FIELDS mà `new` không có (cùng cấu trúc)."""
    if isinstance(old, dict) and isinstance(new, dict):
        return {
            k: drop_old_only(v, new[k]) if k in new else v
            for k, v in old.items()
            if k in new or k not in OLD_ONLY_FIELDS
        }
    if isinstance(old, list) and isinstance(new, list) and len(old) == len(new):
        return [drop_old_only(o, n) for o, n in zip(old, new, strict=True)]
    return old


def project_like_old(old, new, path="", extra=None):
    """Giữ phần của `new` có trong `old` (cùng cấu trúc), gom đường dẫn các field `new` có thêm vào `extra`."""
    if isinstance(old, dict) and isinstance(new, dict):
        for k in new.keys() - old.keys():
            extra.append((f"{path}.{k}", k))
        return {k: project_like_old(old[k], new[k], f"{path}.{k}", extra) if k in new else new.get(k) for k in old}
    if isinstance(old, list) and isinstance(new, list) and len(old) == len(new):
        return [project_like_old(o, n, f"{path}[]", extra) for o, n in zip(old, new, strict=True)]
    return new


def assert_same_json(old_json, new_json, ctx=None) -> None:
    extra = []
    old_json = drop_old_only(old_json, new_json)
    projected = project_like_old(old_json, new_json, "", extra)
    assert normalize(projected) == normalize(old_json), ctx
    unexpected = sorted({p for p, k in extra if k not in ADDED_FIELDS})
    assert not unexpected, ("field thêm ngoài danh sách cho phép", unexpected, ctx)


def assert_same(old_response, new_response) -> None:
    assert new_response.status_code == old_response.status_code, (old_response.text, new_response.text)
    ct_old = old_response.headers.get("content-type", "")
    if "application/json" in ct_old:
        assert_same_json(old_response.json(), new_response.json())
    else:
        assert new_response.content == old_response.content


@dataclass
class Pair:
    old: AsyncClient
    new: AsyncClient
    tree: SampleTree

    async def get(self, url: str, **params):
        return await self.old.get(url, params=params or None), await self.new.get(url, params=params or None)


@pytest.fixture
def sample_tree(tmp_path) -> SampleTree:
    return make_sample_tree(tmp_path / "sample")


@pytest_asyncio.fixture
async def pair(monkeypatch, tmp_path, sample_tree) -> AsyncIterator[Pair]:
    """Hai client trên hai bản sao của cùng một DB do indexer bản cũ dựng (tasks T019)."""
    base = index_with_old_backend(monkeypatch, sample_tree, tmp_path / "base.db")
    db_old = copy_db(base, tmp_path / "old.db")
    db_new = copy_db(base, tmp_path / "new.db")
    old = old_backend(monkeypatch, sample_tree, db_old)
    previous = new_app.state.studio_paths
    wire_training(new_app, sample_tree.paths(db_new))
    try:
        async with (
            AsyncClient(transport=ASGITransport(app=old.app), base_url="http://old") as c_old,
            AsyncClient(transport=ASGITransport(app=new_app), base_url="http://new") as c_new,
        ):
            yield Pair(c_old, c_new, sample_tree)
    finally:
        wire_training(new_app, previous)

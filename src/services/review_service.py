"""Hàng chờ duyệt và quyết định của Reviewer — hiện thực `ReviewDesk` (roadmap D3, D4; PRD FR7, NFR1).

Vì sao tồn tại: chỉ mục `studio.db` do indexer của app cũ dựng lại nên backend mới chỉ đọc nó; quyết định
duyệt là dữ liệu do người ghi, cần nơi lưu riêng không bị lập chỉ mục xóa. Lưu ở Neon Postgres khi có `DATABASE_URL` và
không đặt `REVIEW_DB_PATH`; không thì SQLite riêng (`REVIEW_DB_PATH`). Chỉ thêm dòng, không sửa / xóa (lịch sử duyệt là
bằng chứng).

Luật (constitution I, II):
- Chỉ vai trò Reviewer ghi được (403). Chưa có đăng nhập: vai trò đến từ header `X-Role` của frontend (D4);
  đây không phải bảo mật, chỉ thay đăng nhập ở MVP.
- Cổng 1 không đạt, hoặc chưa kiểm đủ (còn kiểm tra không chạy được), thì không "Đồng ý" thẳng (409): Từ chối, hoặc
  Vượt cảnh báo kèm lý do. Trạng thái cổng 1 lấy đúng như thanh tiến trình (`gate1_status`).
- Lượt cổng 2 mới nhất không đạt thì chỉ Từ chối được (409), Vượt cảnh báo cũng không: FR11 "không đạt thì không được
  đánh dấu cho lên robot". Chưa chạy cổng 2 thì không chặn.
- Ghi quyết định không gửi lệnh tới robot nào.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

from src.models.gate2 import Gate2Reader, Gate2Verdict
from src.models.review import (
    Gate1Checker,
    ReviewDecision,
    ReviewDecisionRequest,
    ReviewQueueItem,
    StudioMetadataReader,
)
from src.models.training import StudioActionError
from src.services.pipeline_service import gate1_status
from src.services.sql_backend import SqlBackend, SqlSession

_SCHEMA = """
CREATE TABLE IF NOT EXISTS review_decision (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  model_id TEXT NOT NULL,
  decision TEXT NOT NULL CHECK (decision IN ('approve', 'reject', 'override')),
  reason TEXT,
  reviewer TEXT NOT NULL,
  at TEXT NOT NULL,
  gate1_passed INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS review_decision_model ON review_decision (model_id, id);

CREATE TABLE IF NOT EXISTS model_note (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  model_id TEXT NOT NULL,
  author TEXT NOT NULL,
  note TEXT NOT NULL,
  at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS model_note_model ON model_note (model_id, id);
"""

# Cùng bảng trên Postgres; chỉ khác cột tự tăng.
_PG_SCHEMA = _SCHEMA.replace("id INTEGER PRIMARY KEY AUTOINCREMENT", "id BIGSERIAL PRIMARY KEY")


def _now() -> str:
    return datetime.now().strftime("%Y-%m-%dT%H:%M:%S")


def _row(row) -> ReviewDecision:
    data = dict(row)
    data["gate1_passed"] = bool(data["gate1_passed"])
    return ReviewDecision.model_validate(data)


class ReviewStore:
    """Lưu quyết định duyệt, chỉ thêm dòng."""

    def __init__(
        self,
        db_path: str | Path | None = None,
        *,
        database_url: str | None = None,
        database_url_unpooled: str | None = None,
    ):
        self._db = SqlBackend(
            db_path,
            sqlite_schema=_SCHEMA,
            postgres_schema=_PG_SCHEMA,
            database_url=database_url,
            database_url_unpooled=database_url_unpooled,
        )
        self.db_path = self._db.sqlite_path

    @contextmanager
    def _connect(self) -> Iterator[SqlSession]:
        with self._db.session() as con:
            yield con

    def add(
        self, model_id: str, decision: str, reason: str | None, reviewer: str, at: str, gate1_passed: bool
    ) -> ReviewDecision:
        with self._connect() as con:
            row = con.execute(
                "INSERT INTO review_decision (model_id, decision, reason, reviewer, at, gate1_passed) "
                "VALUES (?, ?, ?, ?, ?, ?) RETURNING *",
                (model_id, decision, reason, reviewer, at, int(gate1_passed)),
            ).fetchone()
        return _row(row)

    def history(self, model_id: str) -> list[ReviewDecision]:
        with self._connect() as con:
            rows = con.execute(
                "SELECT * FROM review_decision WHERE model_id=? ORDER BY id DESC", (model_id,)
            ).fetchall()
        return [_row(r) for r in rows]

    def latest_by_model(self) -> dict[str, ReviewDecision]:
        with self._connect() as con:
            rows = con.execute(
                "SELECT * FROM review_decision WHERE id IN (SELECT MAX(id) FROM review_decision GROUP BY model_id)"
            ).fetchall()
        return {r["model_id"]: _row(r) for r in rows}

    def add_note(self, model_id: str, author: str, note: str, at: str) -> dict:
        with self._connect() as con:
            row = con.execute(
                "INSERT INTO model_note (model_id, author, note, at) VALUES (?, ?, ?, ?) RETURNING *",
                (model_id, author, note, at),
            ).fetchone()
        return dict(row)

    def list_notes(self, model_id: str) -> list[dict]:
        with self._connect() as con:
            rows = con.execute("SELECT * FROM model_note WHERE model_id=? ORDER BY id DESC", (model_id,)).fetchall()
        return [dict(r) for r in rows]


# Tên cũ, giữ cho code và test đang dùng.
SqliteReviewStore = ReviewStore


class ReviewDeskService:
    def __init__(
        self,
        store: ReviewStore,
        gate1: Gate1Checker,
        reader: StudioMetadataReader,
        clock: Callable[[], str] = _now,
        gate2: Gate2Reader | None = None,
    ):
        self.store = store
        self.gate1 = gate1
        self.reader = reader
        self.clock = clock
        self.gate2 = gate2

    def gate2_verdict(self, model_id: str) -> Gate2Verdict | None:
        runs = self.gate2.list_runs(model_id) if self.gate2 else []
        return runs[0].verdict if runs else None

    def queue(self) -> list[ReviewQueueItem]:
        latest = self.store.latest_by_model()
        items = []
        for model in self.reader.list_models():
            result = self.gate1.check(model.id)
            if result is None:
                continue
            items.append(
                ReviewQueueItem(
                    model_id=model.id,
                    name=model.name,
                    run_id=model.run_id,
                    robot_id=model.robot_id,
                    dataset_id=model.dataset_id,
                    gate1_passed=result.passed,
                    gate1_failed=sum(c.status == "fail" for c in result.checks),
                    gate1_warnings=sum(c.status == "warn" for c in result.checks),
                    gate1_status=gate1_status(result.checks),
                    gate2_verdict=self.gate2_verdict(model.id),
                    latest=latest.get(model.id),
                )
            )
        # Chưa có quyết định lên trước; trong mỗi nhóm giữ thứ tự của chỉ mục.
        return sorted(items, key=lambda i: i.latest is not None)

    def history(self, model_id: str) -> list[ReviewDecision]:
        return self.store.history(model_id)

    def notes(self, model_id: str) -> list[dict]:
        return self.store.list_notes(model_id)

    def add_note(self, model_id: str, author: str, note: str) -> dict:
        return self.store.add_note(model_id, author, note.strip(), self.clock())

    def decide(self, request: ReviewDecisionRequest, role: str | None) -> ReviewDecision:
        if (role or "").strip().lower() != "reviewer":
            raise StudioActionError(
                403, "Chỉ người duyệt ghi được quyết định duyệt: đổi vai trò ở góc trên bên phải"
            )
        result = self.gate1.check(request.model_id)
        if result is None:
            raise StudioActionError(404, "model not found")
        if request.decision != "reject" and self.gate2_verdict(request.model_id) == "fail":
            raise StudioActionError(
                409, "Kiểm tra trên thiết bị không đạt nên không được cho lên robot: chỉ Từ chối được"
            )
        status = gate1_status(result.checks)
        if request.decision == "approve" and (not result.passed or status not in ("pass", "warn")):
            what = "chưa kiểm đủ (còn kiểm tra chưa chạy)" if status == "incomplete" else "chưa đạt"
            raise StudioActionError(
                409, f"Kiểm tra tĩnh {what} nên không Đồng ý thẳng được: chọn Từ chối, hoặc Vượt cảnh báo kèm lý do"
            )
        reason = request.reason.strip() if request.reason else None
        return self.store.add(
            request.model_id, request.decision, reason, request.reviewer.strip(), self.clock(), result.passed
        )

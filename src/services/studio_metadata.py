"""Metadata model / robot / dataset cho cổng 1, review và pipeline — hiện thực `StudioMetadataReader`.

Gộp từ nhánh dev 17/11: cổng 1, review, pipeline của Khoa (`gate1_service`, `review_service`, `pipeline_service`) đọc
metadata qua Protocol `StudioMetadataReader` (`src/models/review.py`). Bản của Khoa đặt các hàm này trong repository đọc DB
của backend cũ. Ở đây đọc DB riêng của backend mới (kết nối chỉ đọc, `StudioPaths`), lỗi DB → `StudioUnavailableError`
(503 kèm mã lỗi), như mọi route Training.

Tách khỏi `SqliteStudioRepository` vì repository đó đã có `list_models(robot, only_final, include_hidden)` cho
`GET /api/models` (hợp đồng như bản cũ); Protocol của cổng 1 cần `list_models()` trả `ModelMeta`. Truy vấn chép từ bản
của Khoa.
"""

from __future__ import annotations

import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager

from src.models.review import ModelMeta, RobotMeta
from src.models.training import DatasetDetail
from src.services.studio_db import StudioPaths, jload, unusable_db_as_unavailable
from src.services.studio_repository import SqliteStudioRepository
from src.services.training_inputs import model_input_metadata


class SqliteStudioMetadata:
    def __init__(self, paths: StudioPaths):
        self.paths = paths
        self._datasets = SqliteStudioRepository(paths)

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        con = self.paths.connect_ro()
        try:
            with unusable_db_as_unavailable(self.paths.require_db()):
                yield con
        finally:
            con.close()

    @staticmethod
    def _with_cameras(row: sqlite3.Row) -> dict:
        data = dict(row)
        data["cameras"] = jload(data.get("cameras"), [])
        return data

    def _model(self, row: sqlite3.Row) -> ModelMeta:
        data = self._with_cameras(row)
        return ModelMeta.model_validate({**data, **model_input_metadata(self.paths.data_root, data)})

    def list_models(self) -> list[ModelMeta]:
        with self._connect() as con:
            found = con.execute("SELECT * FROM model WHERE hidden=0 ORDER BY run_id, checkpoint, id").fetchall()
        return [self._model(r) for r in found]

    def get_model(self, model_id: str) -> ModelMeta | None:
        with self._connect() as con:
            row = con.execute("SELECT * FROM model WHERE id=? AND hidden=0", (model_id,)).fetchone()
        return None if row is None else self._model(row)

    def get_robot(self, robot_id: str) -> RobotMeta | None:
        with self._connect() as con:
            row = con.execute("SELECT * FROM robot WHERE id=?", (robot_id,)).fetchone()
        if row is None:
            return None
        data = self._with_cameras(row)
        data["sensors"] = jload(data.get("sensors"), {})
        return RobotMeta.model_validate(data)

    def get_dataset(self, dataset_id: str) -> DatasetDetail | None:
        return self._datasets.get_dataset(dataset_id)

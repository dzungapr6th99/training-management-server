"""Kiểm tra tính toán độ phủ yếu tố môi trường và danh sách đối tượng của dataset."""

from __future__ import annotations

import json
from pathlib import Path

from src.services.dataset_coverage import compute_dataset_coverage


def test_compute_dataset_coverage_from_scope_and_tasks_jsonl(tmp_path: Path):
    meta = tmp_path / "meta"
    meta.mkdir()
    (meta / "tasks.jsonl").write_text(
        "\n".join(
            [
                json.dumps({"task_index": 0, "task": "pick the red box from the bin in row 3, column 1"}),
                json.dumps({"task_index": 1, "task": "pick the red box from the bin in row 4, column 2"}),
                json.dumps({"task_index": 2, "task": "pick the blue bottle from the bin in row 3, column 2"}),
            ]
        ),
        encoding="utf-8",
    )
    (meta / "scope.json").write_text(
        json.dumps(
            {
                "groups": {"visual": {"applied": True}, "spatial": {"applied": True}, "geometry": {"applied": False}, "physical": {"applied": True}},
                "per_episode": [
                    {"seed": 1, "scope": {"visual": 50.0, "spatial": 50.0, "physical": 50.0}, "varied": []},
                    {"seed": 2, "scope": {"visual": 20.0, "spatial": 80.0, "physical": 50.0}, "varied": ["visual", "spatial"]},
                ],
            }
        ),
        encoding="utf-8",
    )
    out = compute_dataset_coverage(tmp_path)
    assert out is not None
    env = out["environment"]
    assert env["summary"]["total_episodes"] == 2
    assert env["summary"]["full_covered"] == 2
    assert env["summary"]["full_total"] == 27
    assert env["difficulty"][0]["count"] == 1
    assert env["difficulty"][2]["count"] == 1
    assert len(out["objects"]) == 2
    assert out["objects"][0]["name"] == "red box"
    assert out["objects"][0]["task_count"] == 2

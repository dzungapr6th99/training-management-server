import runpy
from pathlib import Path, PurePosixPath

import numpy as np
import pytest

SCRIPT = (
    Path(__file__).resolve().parents[2]
    / "apps/Training-Management-Server/scripts/prepare_xiaomi_franka_data.py"
)


@pytest.mark.parametrize("wrist_end", [4, 4 - 1 / 30])
def test_franka_annotation_aligns_both_videos_and_all_joints(wrist_end):
    script = runpy.run_path(str(SCRIPT))
    state = np.zeros((60, 8))
    action = np.broadcast_to(np.arange(8), (60, 8)).tolist()
    detail = {
        "length": 60,
        "fps": 30,
        "task": "Pick an object",
        "videos": {
            "front": {"from": 1, "to": 3, "chunk": 0, "file": 1, "available": True},
            "wrist": {"from": 2, "to": wrist_end, "chunk": 0, "file": 2, "available": True},
        },
    }
    convert = script["episode_data"]
    convert.__globals__["get_json"] = lambda url: (
        {"state": state.tolist(), "action": action, "frames": list(range(60))}
        if url.endswith("/series") else detail
    )
    if wrist_end != 4:
        with pytest.raises(ValueError, match="Video wrist does not align"):
            convert("http://studio/episodes", PurePosixPath("/data/dataset"), 0)
        return

    _, annotation, delta = convert("http://studio/episodes", PurePosixPath("/data/dataset"), 0)
    assert annotation["instruction"]["general"][0]["images"] == [
        "observations.front", "observations.wrist",
    ]
    assert annotation["observations"]["front"][0]["start"] == 30
    assert annotation["observations"]["wrist"][0]["start"] == 60
    assert annotation["observations"]["wrist"][0]["path"].endswith(
        "observation.images.wrist/chunk-000/file-002.mp4"
    )
    assert delta.shape == (31, 30, 8)
    np.testing.assert_array_equal(delta[-1, -1], np.arange(8))

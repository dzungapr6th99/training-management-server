import json
import runpy
import sys
from pathlib import Path, PurePosixPath

import numpy as np
import pytest

SCRIPTS = Path(__file__).resolve().parents[2] / "apps/Training-Management-Server/scripts"
SHOP2_INFO = Path("E:/AI-20K/datasets/lerobot/shop2_reach_v3_depth_x2/meta/info.json")


@pytest.fixture
def scripts(monkeypatch):
    monkeypatch.syspath_prepend(str(SCRIPTS))
    yield
    for name in ("xr0_u8", "widen_xiaomi_weights"):
        sys.modules.pop(name, None)


def test_u8_layout_covers_46_joints_from_native_slots(scripts):
    import xr0_u8

    assert xr0_u8.DIM == len(set(xr0_u8.JOINTS)) == 46
    sources = xr0_u8.native_sources()
    left_arm = [slot for slot, _ in sources[:6]]
    right_arm = [slot for slot, _ in sources[22:28]]
    assert left_arm == list(range(7, 13)) and right_arm == list(range(21, 27))
    assert {slot for slot, _ in sources[6:22]} == {6} and {slot for slot, _ in sources[28:44]} == {20}
    assert sources[44:] == [(None, 0.0), (None, 0.0)]
    if SHOP2_INFO.is_file():  # the order the shop2 datasets record
        names = json.loads(SHOP2_INFO.read_text(encoding="utf-8"))["features"]["observation.state"]["names"]
        assert names == xr0_u8.JOINTS


def test_u8_annotation_reuses_head_video_and_46_joints(scripts):
    script = runpy.run_path(str(SCRIPTS / "prepare_xiaomi_u8_data.py"))
    count = 40
    state = np.zeros((count, 46))
    action = np.broadcast_to(np.arange(46), (count, 46)).tolist()
    detail = {"length": count, "fps": 25, "task": "Give me the cola",
              "videos": {"camera1": {"from": 2, "to": 2 + count / 25, "chunk": 0, "file": 3, "available": True}}}
    convert = script["episode_data"]
    convert.__globals__["get_json"] = lambda url: (
        {"state": state.tolist(), "action": action, "frames": list(range(count))}
        if url.endswith("/series") else detail
    )
    _, annotation, delta = convert("http://studio/episodes", PurePosixPath("/data/ds"), 7)
    video, = annotation["observations"]["camera1"]
    assert video["start"] == 50 and video["end"] == 90
    assert video["path"].endswith("observation.images.camera1/chunk-000/file-003.mp4")
    turns = annotation["instruction"]["general"][0]["conversations"]
    assert turns[0]["value"].count("<image>") == 1 and turns[0]["value"].endswith("Give me the cola")
    assert len(annotation["proprios"]["u8_joints"][0]) == 46
    assert delta.shape == (count - 30 + 1, 30, 46)
    np.testing.assert_array_equal(delta[-1, -1], np.arange(46))

    detail["videos"]["camera1_depth"] = {**detail["videos"]["camera1"], "file": 4}
    views = ["camera1", "camera1_depth"]
    _, annotation, _ = convert("http://studio/episodes", PurePosixPath("/data/ds"), 7, cameras=views)
    general, = annotation["instruction"]["general"]
    assert general["images"] == ["observations.camera1", "observations.camera1_depth"]
    assert general["conversations"][0]["value"].startswith(
        "# Head View\n<image>\n# Head Depth View\n<image>\n")
    assert annotation["observations"]["camera1_depth"][0]["path"].endswith(
        "observation.images.camera1_depth/chunk-000/file-004.mp4")
    with pytest.raises(ValueError, match="camera1 first"):
        script["parse_cameras"]("camera1_depth,camera1")

    with pytest.raises(ValueError, match="46 ordered joints"):
        script["check_dataset"]({"split": "train", "feature_names": {"state": ["j"] * 46, "action": []}})


def test_widen_keeps_native_slots_and_zeroes_the_head(scripts):
    torch = pytest.importorskip("torch")
    from widen_xiaomi_weights import widen
    from xr0_u8 import native_sources

    gen = torch.Generator().manual_seed(0)
    module = {  # XR-0's MLPProjector: Linear, act, Linear; the output projector's hidden width is its output width
        "model.state_projector.layers.0.weight": torch.randn(8, 32, generator=gen),
        "model.state_projector.layers.2.weight": torch.randn(8, 8, generator=gen),
        "model.action_projector.layers.0.weight": torch.randn(8, 32, generator=gen),
        "model.action_projector.layers.2.weight": torch.randn(8, 8, generator=gen),
        "model.action_output_layer.layers.0.weight": torch.randn(32, 8, generator=gen),
        "model.action_output_layer.layers.2.weight": torch.randn(32, 32, generator=gen),
        "model.vlm.other": torch.randn(3),
    }
    out, changed = widen(module)
    assert len(changed) == 4 and out["model.vlm.other"] is module["model.vlm.other"]
    state_in = out["model.state_projector.layers.0.weight"]
    assert state_in.shape == (8, 46)
    torch.testing.assert_close(state_in[:, 0], module["model.state_projector.layers.0.weight"][:, 7])
    torch.testing.assert_close(state_in[:, 6], module["model.state_projector.layers.0.weight"][:, 6] / 16)
    assert not state_in[:, 44:].any()
    assert out["model.action_output_layer.layers.0.weight"].shape == (46, 8)
    assert out["model.action_output_layer.layers.2.weight"].shape == (46, 46)

    def head(params, x):
        hidden = torch.nn.functional.silu(x @ params["model.action_output_layer.layers.0.weight"].T)
        return hidden @ params["model.action_output_layer.layers.2.weight"].T

    x = torch.randn(5, 8, generator=gen)
    native, wide = head(module, x), head(out, x)
    for joint, (slot, _) in enumerate(native_sources()):
        torch.testing.assert_close(wide[:, joint], native[:, slot] if slot is not None else torch.zeros(5))

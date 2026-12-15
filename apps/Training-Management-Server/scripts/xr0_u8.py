"""Yellowarm + ORCA layouts for Xiaomi XR-0: more joints than XR-0's native 32 slots.

XR0_U8_LAYOUT picks the robot: "u8" (default, 46 joints) or "twinbelt" (49: six arm joints + wrist per side, waist).

Shared by the data preparation, the weight widening, the trainer and the policy server. Numpy only.
"""

import os

LAYOUT = os.environ.get("XR0_U8_LAYOUT", "u8")
if LAYOUT not in ("u8", "twinbelt"):
    raise ValueError(f"XR0_U8_LAYOUT: u8 or twinbelt, got {LAYOUT!r}")
HORIZON = 30
CAMERA = "camera1"  # head RGB, the only camera on the real U8
# Images the dataset can give XR-0, in prompt order: head RGB and the same camera's depth as grey video.
VIEWS = {"camera1": "Head View", "camera1_depth": "Head Depth View"}
FINGERS = ["thumb_mcp", "thumb_abd", "thumb_pip", "thumb_dip",
           "index_abd", "index_mcp", "index_pip", "middle_abd", "middle_mcp", "middle_pip",
           "ring_abd", "ring_mcp", "ring_pip", "pinky_abd", "pinky_mcp", "pinky_pip"]
ARM = [*(f"yellowarm_joint{i}" for i in range(1, 7 if LAYOUT == "twinbelt" else 6)), "wrist"]
JOINTS = [*(f"{side}_{name}" for side in ("left", "right") for name in (*ARM, *FINGERS)),
          *(["waist_yaw"] if LAYOUT == "twinbelt" else []), "head_camera_pan_joint", "head_camera_tilt_joint"]
DIM = len(JOINTS)  # 46 or 49

# XR-0 native slots (mibot.utils.io.ACTION_PARTS): left gripper 6, left joints 7:13, right gripper 20,
# right joints 21:27. The widened projections start each U8 joint from the native slot below; None = zero init.
NATIVE_LEFT_JOINTS, NATIVE_RIGHT_JOINTS = range(7, 13), range(21, 27)
NATIVE_LEFT_GRIPPER, NATIVE_RIGHT_GRIPPER = 6, 20


def native_sources():
    """For each joint of the layout: (native XR-0 slot or None, input scale)."""
    sources = []
    for side, joints, gripper in (("left", NATIVE_LEFT_JOINTS, NATIVE_LEFT_GRIPPER),
                                  ("right", NATIVE_RIGHT_JOINTS, NATIVE_RIGHT_GRIPPER)):
        sources += [(slot, 1.0) for slot in joints]
        sources += [(None, 0.0)] * (len(ARM) - len(joints))  # TwinBelt wrist: XR-0 has six arm joints
        # 16 finger joints share the gripper: same output row each, input column split 16 ways.
        sources += [(gripper, 1.0 / len(FINGERS))] * len(FINGERS)
    sources += [(None, 0.0)] * (DIM - len(sources))  # waist, head pan/tilt
    assert len(sources) == DIM
    return sources


def prompt(task, cameras=(CAMERA,)):
    """The conversation for these views; JsonDataset._prompt adds ' /no_cot' and the '<cot></cot>' answer."""
    views = "".join(f"# {VIEWS[camera]}\n<image>\n" for camera in cameras)
    return {"images": [f"observations.{camera}" for camera in cameras],
            "conversations": [
                {"from": "human", "value": f"{views}Generate robot actions for the task:\n{task}"},
                {"from": "gpt", "value": "<bot></bot>"},
            ]}


def parse_cameras(text):
    cameras = [c.strip() for c in text.split(",") if c.strip()]
    if not cameras or cameras[0] != CAMERA or len(set(cameras)) != len(cameras) or set(cameras) - set(VIEWS):
        raise ValueError(f"XR-0 U8 views: {CAMERA} first, then optionally camera1_depth; got {text!r}")
    return cameras

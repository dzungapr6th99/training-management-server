"""Play the YellowArm ROS scene with Isaac Sim's Python."""
import argparse
import time
from pathlib import Path

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--seconds", type=float)
args = parser.parse_args()
scene = Path(__file__).resolve().parents[5] / "robot-resource/yellowarm_orca_dual/usd/YellowArm_Two_ORCA_ros.usda"
if not scene.is_file():
    parser.error(f"Scene not found: {scene}")

from isaacsim import SimulationApp  # noqa: E402

app = SimulationApp({"headless": False, "width": 1280, "height": 720})
try:
    import omni.kit.app
    import omni.timeline
    import omni.usd

    extensions = omni.kit.app.get_app().get_extension_manager()
    extensions.set_extension_enabled_immediate("isaacsim.ros2.bridge", True)
    if not extensions.is_extension_enabled("isaacsim.ros2.bridge"):
        raise RuntimeError("Isaac Sim could not enable its ROS 2 Bridge")
    if not omni.usd.get_context().open_stage(str(scene)):
        raise RuntimeError(f"Isaac Sim could not open {scene}")
    timeline = omni.timeline.get_timeline_interface()
    timeline.play()
    print(f"Playing {scene.name}", flush=True)
    started = time.monotonic()
    while app.is_running() and (args.seconds is None or time.monotonic() - started < args.seconds):
        app.update()
    timeline.stop()
finally:
    app.close()

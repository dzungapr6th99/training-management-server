"""Record /yellowarm_sim joint_command, joint_states and camera rates while a chat command runs.

Run on the Jetson (ROS 2 sourced, same ROS_DOMAIN_ID as Isaac Sim), then send the chat instruction:

    python3 vla_motion_probe.py --seconds 20

Prints one JSON summary. It only subscribes and never publishes.
"""
import argparse
import json
import time

import rclpy
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image, JointState

parser = argparse.ArgumentParser()
parser.add_argument("--seconds", type=float, default=20)
parser.add_argument("--namespace", default="/yellowarm_sim")
parser.add_argument("--cameras", default="camera1,camera2,camera3")
args = parser.parse_args()

rclpy.init()
node = rclpy.create_node("vla_motion_probe")
commands, states = [], []
frames = {name: [] for name in args.cameras.split(",") if name}


def record(store):
    def callback(message):
        store.append((time.monotonic(), dict(zip(message.name, message.position))))

    return callback


node.create_subscription(JointState, f"{args.namespace}/joint_command", record(commands), 100)
node.create_subscription(JointState, f"{args.namespace}/joint_states", record(states), qos_profile_sensor_data)
for name, store in frames.items():
    node.create_subscription(
        Image, f"{args.namespace}/{name}/image_raw", lambda _m, s=store: s.append(time.monotonic()), qos_profile_sensor_data
    )

end = time.monotonic() + args.seconds
while time.monotonic() < end:
    rclpy.spin_once(node, timeout_sec=0.05)


def rate(stamps):
    return round((len(stamps) - 1) / (stamps[-1] - stamps[0]), 2) if len(stamps) > 1 else 0.0


summary = {
    "joint_command_count": len(commands),
    "joint_command_hz": rate([t for t, _ in commands]),
    "joint_states_count": len(states),
    "joint_states_hz": rate([t for t, _ in states]),
    "camera_hz": {name: rate(stamps) for name, stamps in frames.items()},
}
if commands:
    names = list(commands[0][1])
    swing = {n: max(c[n] for _, c in commands) - min(c[n] for _, c in commands) for n in names if n in commands[0][1]}
    summary["command_swing_rad_top10"] = dict(sorted(swing.items(), key=lambda item: -item[1])[:10])
    summary["command_swing_rad_max"] = max(swing.values())
    if states:
        first_state = states[0][1]
        last_state = states[-1][1]
        last_command = commands[-1][1]
        moved = {n: abs(last_state[n] - first_state[n]) for n in names if n in last_state and n in first_state}
        error = {n: abs(last_command[n] - last_state[n]) for n in names if n in last_state}
        summary["state_moved_rad_max"] = max(moved.values()) if moved else None
        summary["state_moved_rad_top10"] = dict(sorted(moved.items(), key=lambda item: -item[1])[:10])
        summary["final_tracking_error_rad_max"] = max(error.values()) if error else None
        summary["final_tracking_error_top10"] = dict(sorted(error.items(), key=lambda item: -item[1])[:10])
print(json.dumps(summary, indent=2))
node.destroy_node()
rclpy.shutdown()

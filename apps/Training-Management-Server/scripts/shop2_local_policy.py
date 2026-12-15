"""Run Shop2 observations and actions through the policy server (localhost, or STUDIO_POLICY_HOST)."""

import os
import socket

import numpy as np
from wire import HOST, recv_msg, send_msg


def smooth_chunk(actions):
    """Symmetric 3-tap filter on a predicted chunk. Preserve both endpoints."""
    out = actions.copy()
    if len(actions) > 2:
        out[1:-1] += 0.25 * np.diff(actions, n=2, axis=0)
    return out


class LocalPolicy:
    def __init__(self, port, joint_count, cam_names=("camera1",)):
        self.port = port
        self.cam_names = list(cam_names)
        self.joint_count = joint_count

    def episode(self, task, expected_steps, exec_steps, observe, apply, *, seed, transform_chunk=None):
        with socket.create_connection((os.environ.get("STUDIO_POLICY_HOST") or HOST, self.port), timeout=120) as conn:
            send_msg(conn, {"cmd": "reset", "seed": seed})
            if not recv_msg(conn).get("ok"):
                raise RuntimeError("Policy server failed to reset")
            done = 0
            while done < expected_steps:
                state, images = observe()
                send_msg(conn, {"state": state, "images": images, "cam_names": self.cam_names,
                                "task": task, "exec_steps": exec_steps})
                actions = np.asarray(recv_msg(conn)["actions"])
                if (actions.ndim != 2 or actions.shape[1] != self.joint_count
                        or not len(actions) or not np.isfinite(actions).all()):
                    raise RuntimeError(f"Invalid policy actions: {actions.shape}")
                chunk = actions[:min(exec_steps, expected_steps - done)]
                if transform_chunk is not None:
                    chunk = transform_chunk(chunk)
                for action in chunk:
                    apply(action)
                    done += 1
            return done

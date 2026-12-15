"""Send benchmark observations to the Jetson and receive its ROS position targets."""
import json
import time
from array import array
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import rclpy
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image, JointState


class JetsonAgent:
    def __init__(self, url, profile, version, joint_names, camera_names, namespace="yellowarm_sim"):
        """`namespace`: the robot's simulation namespace on the Jetson (`VLA_ROBOTS` of the robot-agent), e.g.
        `franka_sim` for the shelf task; the bundle's camera topics are `/<namespace>/<camera>/image_raw`."""
        self.url = url.rstrip("/")
        self.profile = profile
        if not any(p["id"] == profile and p["version"] == version for p in self.request("/models")):
            raise RuntimeError(f"Jetson does not advertise {profile}/{version}")
        self.joint_names = joint_names
        self.commands = deque()
        self.worker = ThreadPoolExecutor(max_workers=1)
        rclpy.init()
        self.node = rclpy.create_node(f"{namespace.split('_')[0]}_gate2_eval")
        self.joints = self.node.create_publisher(JointState, f"/{namespace}/joint_states", qos_profile_sensor_data)
        self.cameras = [
            self.node.create_publisher(Image, f"/{namespace}/{name}/image_raw", qos_profile_sensor_data)
            for name in camera_names
        ]
        self._run = None
        self.subscription = self.node.create_subscription(
            JointState, f"/{namespace}/joint_command", self._receive_command, 32,
        )
        deadline = time.monotonic() + 15
        while time.monotonic() < deadline:
            if self.subscription.get_publisher_count() and self.joints.get_subscription_count():
                break
            rclpy.spin_once(self.node, timeout_sec=0.1)
        else:
            self.close()
            raise RuntimeError("Jetson DDS endpoints did not match before the evaluation deadline")

    def _receive_command(self, command):
        self.commands.append(command)

    def _drop_stale_commands(self, seconds=0.5):
        """Spin out the commands still queued in DDS from the previous episode, then forget them. Clearing the deque
        alone is not enough: unspun messages land after the clear, are executed as the new episode's first steps and,
        because commands are already waiting, the first observation is never sent and the Jetson never infers."""
        deadline = time.monotonic() + seconds
        while time.monotonic() < deadline:
            rclpy.spin_once(self.node, timeout_sec=0.01)
        self.commands.clear()

    def request(self, path, body=None, timeout=10):
        data = None if body is None else json.dumps(body).encode()
        req = Request(self.url + path, data=data, headers={"Content-Type": "application/json"})
        with urlopen(req, timeout=timeout) as response:
            return json.load(response)

    def close(self):
        self.worker.shutdown(wait=True)
        self.node.destroy_node()
        rclpy.shutdown()

    def _set_observation(self, positions, images):
        state = JointState(name=self.joint_names, position=positions.tolist())
        state.header.stamp = self.node.get_clock().now().to_msg()
        frames = []
        for rgb in images:
            height, width, channels = rgb.shape
            if channels != 3:
                raise ValueError("Evaluation cameras must return RGB")
            image = Image(height=height, width=width, step=width * 3, encoding="rgb8")
            image.header.stamp = state.header.stamp
            image.data = array("B", rgb.tobytes())
            frames.append(image)
        return state, frames

    @staticmethod
    def _published(result):
        """publishedSteps of a finished /commands call, or None when a web gateway (the Jetson frontend on :3000) closed the
        long request (502/504): the agent goes on publishing over ROS, so the episode is followed on joint_command alone."""
        try:
            return result.result()["publishedSteps"]
        except HTTPError as exc:
            if exc.code in (502, 504):
                return None
            raise

    def episode(self, task, expected_steps, exec_steps, observe, apply):
        self._drop_stale_commands()
        observation = self._set_observation(*observe())
        result = self.worker.submit(self.request, "/commands", {"profileId": self.profile, "task": task}, 610)
        step = 0
        try:
            while step < expected_steps:
                # Freeze physics while the actor infers, as in the existing evaluation.
                # Refresh observations only at chunk boundaries. Publish images before state.
                deadline = time.monotonic() + 8
                next_observation = 0.0
                while not self.commands:
                    if result.done() and (published := self._published(result)) is not None:
                        if published < expected_steps:
                            raise RuntimeError(f"Jetson stopped after publishing {published} of {expected_steps} steps")
                    now = time.monotonic()
                    if now >= deadline:
                        if result.done() and self._published(result) is not None:
                            raise RuntimeError(f"ROS received {step} of {self._published(result)} published steps")
                        raise TimeoutError(f"No Jetson command at evaluation step {step}")
                    if step % exec_steps == 0 and now >= next_observation:
                        state, frames = observation
                        for publisher, frame in zip(self.cameras, frames, strict=True):
                            publisher.publish(frame)
                        # Let DDS deliver image messages before the state triggers inference.
                        rclpy.spin_once(self.node, timeout_sec=0.01)
                        self.joints.publish(state)
                        next_observation = now + 0.1
                    rclpy.spin_once(self.node, timeout_sec=0.01)

                command = self.commands.popleft()
                targets = dict(zip(command.name, command.position, strict=True))
                if len(command.name) != len(targets) or targets.keys() != set(self.joint_names):
                    raise ValueError("Jetson command joint names differ from the evaluation robot")
                apply([targets[name] for name in self.joint_names])
                step += 1
                if step < expected_steps and step % exec_steps == 0:
                    observation = self._set_observation(*observe())
            try:
                result.result(timeout=8)
            except HTTPError:
                pass
            published = self._published(result)
            if published is None:  # gateway closed the request: ROS delivered every step, which is what counts
                return step
            if step != published:
                raise RuntimeError(f"Jetson published {published} steps, Isaac received {step}")
            return published
        finally:
            if not result.done() or (step < expected_steps and self._published(result) is None):
                self.request("/stop", {})

    # ---------------------------------------------------------------- episodes whose length the caller decides
    # The shelf task's skill ends when the item is out of the shelf (or at its time limit), not after a fixed number of
    # steps: the caller asks for one chunk at a time and ends the command itself. Physics stays frozen while the
    # Jetson infers, as in `episode`.
    def begin(self, task):
        """Start one command on the Jetson (one skill); `chunk` then feeds it observations."""
        self._drop_stale_commands()
        self._steps = 0  # the first chunk may wait for a cold TensorRT engine
        self._run = self.worker.submit(self.request, "/commands", {"profileId": self.profile, "task": task}, 610)

    def chunk(self, positions, images, exec_steps, timeout=8.0, first_timeout=120.0):
        """Publish one observation and return the next `exec_steps` position targets (lists in `joint_names` order).
        Fewer when the Jetson ends the command first. The observation is re-sent every 0.1 s until the first target
        arrives: the robot-agent only infers on a state that arrives after its previous batch."""
        state, frames = self._set_observation(positions, images)
        out = []
        deadline = time.monotonic() + (first_timeout if self._fresh() else timeout)
        next_observation = 0.0
        while len(out) < exec_steps:
            while not self.commands:
                if self._run.done():
                    if out:
                        return out
                    published = self._run.result()["publishedSteps"]
                    raise RuntimeError(f"Jetson ended the command after {published} steps")
                now = time.monotonic()
                if now >= deadline:
                    raise TimeoutError(f"No Jetson command after {len(out)} of {exec_steps} chunk steps")
                if not out and now >= next_observation:
                    for publisher, frame in zip(self.cameras, frames, strict=True):
                        publisher.publish(frame)
                    rclpy.spin_once(self.node, timeout_sec=0.01)  # images reach the Jetson before the state
                    self.joints.publish(state)
                    next_observation = now + 0.1
                rclpy.spin_once(self.node, timeout_sec=0.01)
            command = self.commands.popleft()
            targets = dict(zip(command.name, command.position, strict=True))
            if len(command.name) != len(targets) or targets.keys() != set(self.joint_names):
                raise ValueError("Jetson command joint names differ from the evaluation robot")
            out.append([targets[name] for name in self.joint_names])
            deadline = time.monotonic() + timeout
        self._steps = getattr(self, "_steps", 0) + len(out)
        return out

    def _fresh(self):
        return getattr(self, "_steps", 0) == 0

    def end(self):
        """Stop the command if it is still running; returns the number of steps the Jetson published (None: unknown)."""
        run, self._run, self._steps = self._run, None, 0
        if run is None:
            return None
        if not run.done():
            self.request("/stop", {})
        try:
            return run.result(timeout=8)["publishedSteps"]
        except Exception:  # the command was stopped or failed: the episode result is already decided by the caller
            return None

class JetsonLiveLink:
    """Chat mode: keep the sim a live ROS peer of the Jetson agent (no HTTP, no episode lock-step).

    The sim publishes joint_states (and camera frames) continuously; whenever the user sends a chat command in the
    Jetson frontend the agent starts publishing joint_command and `pop_command` hands them over one per step."""

    def __init__(self, joint_names, camera_names):
        self.joint_names = list(joint_names)
        self.commands = deque(maxlen=400)
        self.executed = ""  # frame_id of the last command handed to the sim
        rclpy.init()
        self.node = rclpy.create_node("yellowarm_chat_sim")
        self.joints = self.node.create_publisher(JointState, "/yellowarm_sim/joint_states", qos_profile_sensor_data)
        self.cameras = [
            self.node.create_publisher(Image, f"/yellowarm_sim/{name}/image_raw", qos_profile_sensor_data)
            for name in camera_names
        ]
        self.node.create_subscription(JointState, "/yellowarm_sim/joint_command", self._receive_command, 32)

    def _receive_command(self, command):
        # rclpy inspects the callback signature, which deque.append (a builtin) does not have.
        self.commands.append(command)

    def spin(self):
        rclpy.spin_once(self.node, timeout_sec=0.0)

    def pop_command(self):
        """Next joint_command as {name: position}, or None when the agent is idle."""
        if not self.commands:
            return None
        command = self.commands.popleft()
        self.executed = command.header.frame_id
        return dict(zip(command.name, command.position))

    def clear_commands(self):
        self.commands.clear()

    def publish(self, positions, images=None, echo=False):
        """Publish camera frames first (when given), then the state that triggers the agent's next inference.

        echo: name the last executed command in the state's frame_id (":cam" = the frames above belong to this state).
        The agent then infers the next chunk while the robot moves; without it, it stops the robot after every chunk."""
        stamp = self.node.get_clock().now().to_msg()
        for publisher, rgb in zip(self.cameras, images or [], strict=False):
            height, width, channels = rgb.shape
            if channels != 3:
                raise ValueError("Chat cameras must return RGB")
            frame = Image(height=height, width=width, step=width * 3, encoding="rgb8")
            frame.header.stamp = stamp
            frame.data = array("B", rgb.tobytes())
            publisher.publish(frame)
        state = JointState(name=self.joint_names, position=[float(v) for v in positions])
        state.header.stamp = stamp
        if echo and self.executed:
            state.header.frame_id = self.executed + (":cam" if images else "")
        self.joints.publish(state)

    def close(self):
        self.node.destroy_node()
        rclpy.shutdown()

"""Generate a tiny ONNX bundle for the Rust CPU smoke test."""
import hashlib
import json
import sys
from pathlib import Path

import onnx
from onnx import TensorProto, helper

folder = Path(sys.argv[1]) / "fixture" / "v1"
folder.mkdir(parents=True, exist_ok=True)
axes = helper.make_tensor("axes", TensorProto.INT64, [1], [1])
repeats = helper.make_tensor("repeats", TensorProto.INT64, [3], [1, 2, 1])
graph = helper.make_graph(
    [helper.make_node("Unsqueeze", ["state", "axes"], ["step"]),
     helper.make_node("Tile", ["step", "repeats"], ["actions"])],
    "fixture",
    [helper.make_tensor_value_info("state", TensorProto.FLOAT, [1, 1])],
    [helper.make_tensor_value_info("actions", TensorProto.FLOAT, [1, 2, 1])],
    initializer=[axes, repeats],
)
model = helper.make_model(graph, ir_version=8, opset_imports=[helper.make_opsetid("", 17)])
onnx.checker.check_model(model)
onnx.save(model, folder / "policy.onnx")
digest = hashlib.sha256((folder / "policy.onnx").read_bytes()).hexdigest()
manifest = {
    "schema": 3, "control_hz": 25, "id": "fixture", "version": "v1", "family": "act", "robot_id": "fixture_robot",
    "uses_task": False, "state_dim": 1, "action_dim": 1, "chunk_size": 2, "exec_steps": 2, "denoise_steps": 0,
    "cameras": [],
    "joint_map": {"state": ["source"], "action": ["target"]},
    "normalization": {"state": {"mean": [1], "std": [2]}, "action": {"mean": [0], "std": [1]}},
    "joint_limits": {"target": [-0.08, 0.08]}, "joint_velocity_limits": {"target": 1},
    "graphs": {"main": {"file": "policy.onnx", "inputs": {"state": "state"}, "outputs": {"actions": "actions"}}},
    "sha256": {"policy.onnx": digest},
}
(folder / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

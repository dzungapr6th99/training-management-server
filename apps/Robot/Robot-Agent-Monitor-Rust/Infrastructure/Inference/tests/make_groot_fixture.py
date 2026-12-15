"""Generate a tiny GR00T-layout bundle (encoder, denoise, decode) for the Rust CPU tests.

    python make_groot_fixture.py <models_dir>

Writes the bundle to <models_dir>/groot_fixture/v1 and prints the expected raw action used by runtime.rs's test.
The graphs are toy functions with closed forms, so the Rust test can check the whole path: task tokens, image and state
inputs, the int64 denoise timesteps from groot.json and the decode graph. The denoise graph multiplies `sample` by 0, so the
random noise drawn by the runtime does not change the result.
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
from tokenizers import Tokenizer, models, pre_tokenizers

root = Path(sys.argv[1])
folder = root / "groot_fixture" / "v1"
folder.mkdir(parents=True, exist_ok=True)
F, I64, B = TensorProto.FLOAT, TensorProto.INT64, TensorProto.BOOL
CHUNK, ACTION, NOISE_DIM, SIDE = 2, 1, 3, 4
TIMESTEPS = [0, 250, 500, 750]
VOCAB = {"[UNK]": 0, "pick": 1, "up": 2, "the": 3, "cube": 4}


def const(name, value, dtype=np.float32):
    return numpy_helper.from_array(np.asarray(value, dtype=dtype), name)


def vi(name, elem, shape):
    return helper.make_tensor_value_info(name, elem, shape)


def save(name, nodes, inputs, outputs, initializers):
    graph = helper.make_graph(nodes, name, inputs, outputs, initializer=initializers)
    model = helper.make_model(graph, ir_version=8, opset_imports=[helper.make_opsetid("", 17)])
    onnx.checker.check_model(model)
    onnx.save(model, folder / f"{name}.onnx")


# encoder: vl_embeds = ids * [1, 2]; state_features = state * [1, -1] + mean(image); masks from the ids
save("encoder", [
    helper.make_node("Cast", ["task_ids"], ["ids_f"], to=F),
    helper.make_node("Unsqueeze", ["ids_f", "axis2"], ["ids3"]),
    helper.make_node("Mul", ["ids3", "k_vl"], ["vl_embeds"]),
    helper.make_node("ReduceMean", ["image_camera1"], ["img_mean"], keepdims=0),
    helper.make_node("Unsqueeze", ["state", "axis1"], ["st3"]),
    helper.make_node("Mul", ["st3", "k_sf"], ["st_k"]),
    helper.make_node("Add", ["st_k", "img_mean"], ["state_features"]),
    helper.make_node("Greater", ["ids_f", "threshold"], ["image_mask"]),
    helper.make_node("Equal", ["task_ids", "task_ids"], ["attn_mask"]),
], [vi("state", F, [1, 1]), vi("image_camera1", F, [1, 3, SIDE, SIDE]), vi("task_ids", I64, [1, "T"])],
    [vi("vl_embeds", F, [1, "T", 2]), vi("state_features", F, [1, 1, 2]), vi("image_mask", B, [1, "T"]),
     vi("attn_mask", B, [1, "T"])],
    [const("axis2", [2], np.int64), const("axis1", [1], np.int64), const("k_vl", [[[1.0, 2.0]]]),
     const("k_sf", [[[1.0, -1.0]]]), const("threshold", 2.5)])

# denoise: next = 0 * sample + 0.25 * (mean(vl) + mean(sf) + #image tokens + 1e-4 * #tokens + 1e-3 * timestep)
save("denoise", [
    helper.make_node("ReduceMean", ["vl_embeds"], ["vl_mean"], keepdims=0),
    helper.make_node("ReduceMean", ["state_features"], ["sf_mean"], keepdims=0),
    helper.make_node("Cast", ["image_mask"], ["im_f"], to=F),
    helper.make_node("ReduceSum", ["im_f"], ["n_img"], keepdims=0),
    helper.make_node("Cast", ["attn_mask"], ["am_f"], to=F),
    helper.make_node("ReduceSum", ["am_f"], ["n_attn"], keepdims=0),
    helper.make_node("Mul", ["n_attn", "c1e4"], ["n_attn_s"]),
    helper.make_node("Cast", ["timestep"], ["t_f"], to=F),
    helper.make_node("ReduceMean", ["t_f"], ["t_mean"], keepdims=0),
    helper.make_node("Mul", ["t_mean", "c1e3"], ["t_s"]),
    helper.make_node("Add", ["vl_mean", "sf_mean"], ["a1"]),
    helper.make_node("Add", ["a1", "n_img"], ["a2"]),
    helper.make_node("Add", ["a2", "n_attn_s"], ["a3"]),
    helper.make_node("Add", ["a3", "t_s"], ["total"]),
    helper.make_node("Mul", ["total", "quarter"], ["inc"]),
    helper.make_node("Mul", ["sample", "zero"], ["zeroed"]),
    helper.make_node("Add", ["zeroed", "inc"], ["next_sample"]),
], [vi("sample", F, [1, CHUNK, NOISE_DIM]), vi("timestep", I64, [1]), vi("vl_embeds", F, [1, "T", 2]),
    vi("state_features", F, [1, 1, 2]), vi("image_mask", B, [1, "T"]), vi("attn_mask", B, [1, "T"])],
    [vi("next_sample", F, [1, CHUNK, NOISE_DIM])],
    [const("c1e4", 1e-4), const("c1e3", 1e-3), const("quarter", 0.25), const("zero", 0.0)])

# decode: actions = 2 * sample[..., :1] + 1
save("decode", [
    helper.make_node("Slice", ["sample", "starts", "ends", "axes"], ["head"]),
    helper.make_node("Mul", ["head", "two"], ["scaled"]),
    helper.make_node("Add", ["scaled", "one"], ["actions"]),
], [vi("sample", F, [1, CHUNK, NOISE_DIM])], [vi("actions", F, [1, CHUNK, ACTION])],
    [const("starts", [0], np.int64), const("ends", [ACTION], np.int64), const("axes", [2], np.int64),
     const("two", 2.0), const("one", 1.0)])

tokenizer = Tokenizer(models.WordLevel(VOCAB, unk_token="[UNK]"))
tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
tokenizer.save(str(folder / "tokenizer.json"))
(folder / "groot.json").write_text(json.dumps({
    "formalize_language": True, "max_task_tokens": 8, "noise_shape": [1, CHUNK, NOISE_DIM],
    "denoise_steps": len(TIMESTEPS), "timesteps": TIMESTEPS, "camera_order": ["camera1"],
    "prefix_ids": [], "suffix_ids": [], "image_token_id": 0}), encoding="utf-8")


def graph(file, inputs, outputs):
    return {"file": file, "inputs": {n: n for n in inputs}, "outputs": {n: n for n in outputs}}


features = ["vl_embeds", "state_features", "image_mask", "attn_mask"]
(folder / "manifest.json").write_text(json.dumps({
    "schema": 3, "control_hz": 25, "id": "groot_fixture", "version": "v1", "family": "groot",
    "robot_id": "fixture_robot", "uses_task": True, "state_dim": 1, "action_dim": ACTION, "chunk_size": CHUNK,
    "exec_steps": CHUNK, "denoise_steps": len(TIMESTEPS),
    "cameras": [{"key": "camera1", "topic": "/fixture_sim/camera1/image_raw", "width": SIDE, "height": SIDE}],
    "joint_map": {"state": ["source"], "action": ["target"]},
    "normalization": {"state": {"mean": [0.0], "std": [1.0]}, "action": {"mean": [0.0], "std": [1.0]}},
    "joint_limits": {"target": [-10.0, 10.0]}, "joint_velocity_limits": {"target": 100.0},
    "graphs": {
        "encoder": graph("encoder.onnx", ["state", "image_camera1", "task_ids"], features),
        "denoise": graph("denoise.onnx", ["sample", "timestep", *features], ["next_sample"]),
        "decode": graph("decode.onnx", ["sample"], ["actions"]),
    },
    "sha256": {f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in sorted(folder.iterdir())},
}), encoding="utf-8")

# Expected raw action for state=0.5, a uniform gray camera of 128/255, the task "Pick up the cube." (ids 1 2 3 4)
ids = np.array([1, 2, 3, 4], dtype=np.float32)
vl_mean = float((ids[:, None] * np.array([1.0, 2.0], dtype=np.float32)).mean())
gray = np.float32(128) / np.float32(255)
sf_mean = float(np.float32(0.5) * np.float32(0.0) + gray)           # mean of [0.5, -0.5] is 0
total = vl_mean + sf_mean + float((ids > 2.5).sum()) + 1e-4 * len(ids) + 1e-3 * TIMESTEPS[-1]
expected = 2.0 * (0.25 * total) + 1.0
print(f"groot fixture written to {folder}; expected action {expected:.6f}")

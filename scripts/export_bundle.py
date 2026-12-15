"""Export a new LeRobot checkpoint for the Rust simulation agent."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_STORED, ZipFile

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))
from app import config as C  # noqa: E402

RTOL = 1e-3
ATOL = 1e-4
STATE = "observation.state"
ACTION = "action"
TOKENS = "observation.language.tokens"
MASK = "observation.language.attention_mask"
IMAGE_PREFIX = "observation.images."
CAMERA_ALIASES = {"base_0_rgb": "camera1", "left_wrist_0_rgb": "camera2", "right_wrist_0_rgb": "camera3"}
PARITY_SEEDS = (7, 31)


class ParityError(ValueError):
    """The exported ONNX graph does not reproduce the PyTorch policy within RTOL / ATOL. `parity`: one entry per sample."""

    def __init__(self, parity):
        self.parity = parity
        worst = max(parity, key=lambda p: p["max_abs_error"])
        super().__init__(f"ONNX differs from PyTorch on sample {worst['seed']}: max absolute error "
                         f"{worst['max_abs_error']:.6g} (rtol {RTOL:g}, atol {ATOL:g})")


def identifier(value):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,127}", value):
        raise argparse.ArgumentTypeError("expected an identifier containing letters, digits, _ or -")
    return value


def checkpoint_for(args):
    if args.run:
        checkpoints = C.OUTPUTS / args.run / "checkpoints"
        versions = [(int(p.name), p / "pretrained_model") for p in checkpoints.iterdir() if p.name.isdigit()]
        return max((item for item in versions if (item[1] / "config.json").is_file()),
                   default=(None, None))[1] or sys.exit(f"No complete checkpoints under {checkpoints}")
    path = args.checkpoint.expanduser().resolve()
    return path / "pretrained_model" if (path / "pretrained_model").is_dir() else path


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def training_provenance(checkpoint):
    step_dir = checkpoint.parent if checkpoint.name == "pretrained_model" else checkpoint
    state = step_dir / "training_state" / "training_step.json"
    if state.is_file():
        step = read_json(state).get("step")
        if type(step) is int and step >= 0:
            return {"training_steps": step}
    if step_dir.parent.name == "checkpoints" and re.fullmatch(r"[0-9]+", step_dir.name):
        return {"training_steps": int(step_dir.name)}
    return {}


def evaluation_provenance(path, exec_steps):
    if path is None:
        return {}
    result = read_json(path)
    evaluated = result["config"]["exec_steps"]
    if type(evaluated) is not int or evaluated != exec_steps:
        raise ValueError(f"Evaluation config.exec_steps={evaluated!r} differs from --exec-steps={exec_steps}")
    tag = result.get("tag", path.stem)
    if not isinstance(tag, str) or not tag.strip():
        raise ValueError("Evaluation tag must be a nonempty string")
    return {"eval_tag": tag, "eval_exec_steps": evaluated}


def digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def joint_configuration(args):
    from embodiment import Embodiment

    dual = args.robot_id == "yellowarm_orca_dual"
    if not dual and args.embodiment is None:
        raise ValueError("Set --embodiment for the selected robot")
    path = args.embodiment or C.DUAL_EMBODIMENT
    if not path.is_file() and args.embodiment is None:
        path = C.ROOT.parents[1] / "robot-resource" / "yellowarm_orca_dual" / "embodiment.yaml"
    e = Embodiment(path)
    synergies = {}
    space = args.action_space or ("arm_synergy_v1" if dual else "joint_full")
    if dual and space == "arm_synergy_v1":
        import dual_orca_kin as kin

        names = e.spec["synergy_spaces"]["arm_synergy_v1"]["names"]
        for side in kin.SIDES:
            poses = {}
            for joint, closed in kin.HAND_CLOSED.items():
                opened = kin.HAND_OPEN[joint]
                poses[f"{side}_{joint}"] = [opened, kin.THUMB_PRE.get(joint, opened), closed]
            synergies[f"{side}_grasp"] = {
                "poses": poses,
                "thumb": [f"{side}_thumb_mcp", [kin.HAND_OPEN["thumb_mcp"], kin.THUMB_PRE["thumb_mcp"]]],
                "fingers": {
                    f"{side}_{finger}_{joint}": [kin.HAND_OPEN[f"{finger}_{joint}"], kin.HAND_CLOSED[f"{finger}_{joint}"]]
                    for finger in kin.FINGERS for joint in ("mcp", "pip")
                },
            }
    else:
        names = e.action_space(space)
    joints = [joint for name in names for joint in synergies.get(name, {}).get("poses", [name])]
    control_hz = positive_frequency(e.spec["control_hz"], "embodiment control_hz")
    return e.id, control_hz, names, synergies, {j: [e.limits[j]["lower"], e.limits[j]["upper"]] for j in joints}, {
        j: e.limits[j]["velocity"] * e.spec.get("limits", {}).get("vel_scale", 1.0) for j in joints
    }


def positive_frequency(value, label):
    if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
        raise ValueError(f"{label} must be a finite positive number")
    return value


def verify_training_robot(checkpoint, robot_id, embodiment_id, names, control_hz):
    training = checkpoint / "train_config.json"
    if not training.is_file():
        return
    dataset = read_json(training).get("dataset") or {}
    repo_name = str(dataset.get("repo_id") or "").rsplit("/", 1)[-1]
    candidates = [C.DATASETS / repo_name] if repo_name else []
    if dataset.get("root"):
        candidates.insert(0, C.ROOT / dataset["root"])
    info = next((root / "meta/info.json" for root in candidates if (root / "meta/info.json").is_file()), None)
    if info is None:
        return
    metadata = read_json(info)
    if "fps" in metadata:
        fps = positive_frequency(metadata["fps"], "dataset fps")
        if fps != control_hz:
            raise ValueError(f"Embodiment control_hz={control_hz} does not match dataset fps={fps}")
    known_ids = {robot_id, embodiment_id}
    if robot_id == "yellowarm_orca_dual":
        known_ids.add("yellowarm_two_orca_isaac")
    if metadata.get("robot_type") and metadata["robot_type"] not in known_ids:
        raise ValueError(f"Training dataset belongs to {metadata['robot_type']}, not {robot_id}")
    for key in (STATE, ACTION):
        recorded = metadata["features"][key].get("names")
        if key == ACTION and recorded:
            recorded = [name.removesuffix("_target") for name in recorded]
        if recorded and recorded != names:
            raise ValueError(f"Training dataset joint order does not match the embodiment for {key}")


def affine(processor, key, kind, dim, inverse=False):
    import torch

    mode = str(processor.norm_map.get(kind, "IDENTITY")).split(".")[-1]
    if mode == "IDENTITY":
        return torch.zeros(dim), torch.ones(dim)
    stats = processor.stats.get(key)
    if not stats:
        raise ValueError(f"Missing {mode} statistics for {key}")
    if mode != "MEAN_STD":
        raise ValueError(f"Unsupported normalization {mode} for {key}")
    mean = torch.as_tensor(stats["mean"], dtype=torch.float32).reshape(-1)
    scale = torch.as_tensor(stats["std"], dtype=torch.float32).reshape(-1)
    if not inverse:
        scale = scale + processor.eps
    if mean.numel() != dim or scale.numel() != dim:
        raise ValueError(f"Statistics shape does not match {key} ({dim})")
    if not torch.isfinite(mean).all() or not torch.isfinite(scale).all() or torch.any(scale < 0):
        raise ValueError(f"Invalid statistics for {key}")
    if not inverse and torch.any(scale == 0):
        raise ValueError(f"Zero normalization denominator for {key}")
    return mean, scale


def new_tokenizer(pre, folder):
    from tokenizers import Tokenizer

    step = next(step for step in pre.steps if hasattr(step, "input_tokenizer"))
    tokenizer = step.input_tokenizer
    if not tokenizer.is_fast or step.padding != "max_length" or not step.truncation:
        raise ValueError("SmolVLA export needs a fast tokenizer with fixed padding and truncation")
    backend = Tokenizer.from_str(tokenizer.backend_tokenizer.to_str())
    backend.enable_padding(length=step.max_length, direction=step.padding_side,
                           pad_id=tokenizer.pad_token_id, pad_token=tokenizer.pad_token,
                           pad_type_id=tokenizer.pad_token_type_id)
    backend.enable_truncation(step.max_length, direction=tokenizer.truncation_side)
    backend.save(str(folder / "tokenizer.json"))
    return backend


def export_graph(module, tensors, input_names, output_names, folder, name):
    import onnx
    import torch

    file = f"{name}.onnx"
    torch.onnx.export(module.eval(), tensors, folder / file, input_names=input_names,
                      output_names=output_names, opset_version=17, dynamo=False)
    onnx.checker.check_model(str(folder / file))
    return {"file": file, "inputs": dict(zip(input_names, input_names)), "outputs": dict(zip(output_names, output_names))}


def export(args, checkpoint, folder):
    os.environ.setdefault("HF_HOME", str(C.HF_HOME))
    os.environ.setdefault("HF_HUB_OFFLINE", C.HF_HUB_OFFLINE)
    from unittest.mock import patch

    import numpy as np
    import onnxruntime as ort
    import torch
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.policies.factory import get_policy_class, make_pre_post_processors

    cfg = read_json(checkpoint / "config.json")
    if cfg["type"] != args.family or cfg.get("n_obs_steps", 1) != 1:
        raise ValueError("Checkpoint family must match --family and use one observation")
    state_shape = cfg["input_features"][STATE]["shape"]
    action_shape = cfg["output_features"][ACTION]["shape"]
    embodiment_id, control_hz, names, synergies, limits, velocities = joint_configuration(args)
    verify_training_robot(checkpoint, args.robot_id, embodiment_id, names, control_hz)
    if state_shape != [len(names)] or action_shape != [len(names)]:
        raise ValueError(f"Checkpoint dimensions {state_shape}/{action_shape} do not match the selected robot's {len(names)} channels")
    if not all(np.isfinite([*limits[j], velocities[j]]).all() and limits[j][0] < limits[j][1] and velocities[j] > 0
               for j in limits):
        raise ValueError("The selected robot must have finite position and positive velocity limits on all controlled joints")

    if args.family == "groot":
        from export_groot import Unsupported, export_groot

        try:
            return export_groot(args, checkpoint, folder, {
                "control_hz": control_hz, "names": names, "synergies": synergies, "limits": limits,
                "velocities": velocities}, cfg)
        except Unsupported as exc:
            raise ValueError(f"GR00T export: {exc}") from exc

    smol = args.family == "smolvla"
    if smol and (not cfg.get("use_cache", True) or cfg.get("adapt_to_pi_aloha")
                 or cfg.get("use_delta_joint_actions_aloha") or cfg.get("rtc_config")):
        raise ValueError("SmolVLA export requires a cached model with standard YellowArm inputs and RTC disabled")
    config = PreTrainedConfig.from_pretrained(checkpoint)
    config.device = "cpu"
    policy = get_policy_class(args.family).from_pretrained(checkpoint, config=config).to(device="cpu", dtype=torch.float32).eval()
    pre, post = make_pre_post_processors(config, pretrained_path=str(checkpoint),
                                        preprocessor_overrides={"device_processor": {"device": "cpu"}})
    normalizer = next(step for step in pre.steps if type(step).__name__ == "NormalizerProcessorStep")
    unnormalizer = next(step for step in post.steps if type(step).__name__ == "UnnormalizerProcessorStep")
    state_mean, state_scale = affine(normalizer, STATE, "STATE", len(names))
    action_mean, action_scale = affine(unnormalizer, ACTION, "ACTION", len(names), inverse=True)
    mapping = next((step.rename_map for step in pre.steps if hasattr(step, "rename_map")), {})
    reverse_mapping = {new: old for old, new in mapping.items()}
    image_keys = list(config.image_features)
    cameras = []
    for key in image_keys:
        raw_name = reverse_mapping.get(key, key).removeprefix(IMAGE_PREFIX)
        name = identifier(CAMERA_ALIASES.get(raw_name, raw_name))
        channels, h, w = cfg["input_features"][key]["shape"]
        if channels != 3 or not (1 <= h <= 2048 and 1 <= w <= 2048):
            raise ValueError(f"Unsupported camera dimensions for {key}")
        cameras.append({"key": name, "topic": f"/{args.sim_namespace}/{name}/image_raw", "width": w, "height": h})
    if len({camera["key"] for camera in cameras}) != len(cameras):
        raise ValueError("Duplicate camera mapping")
    camera_stats = [affine(normalizer, key, "VISUAL", 3) for key in image_keys]
    tokenizer = new_tokenizer(pre, folder) if smol else None
    steps = config.num_steps if smol else 0
    if not 1 <= args.exec_steps <= min(config.chunk_size, config.n_action_steps):
        raise ValueError("--exec-steps exceeds the checkpoint action horizon")

    class ObservationGraph(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.policy = policy
            for i, (mean, scale) in enumerate(camera_stats):
                self.register_buffer(f"mean_{i}", mean.reshape(1, 3, 1, 1))
                self.register_buffer(f"scale_{i}", scale.reshape(1, 3, 1, 1))

        def forward(self, state, *inputs):
            batch = {STATE: state}
            for i, key in enumerate(image_keys):
                batch[key] = (inputs[i] - getattr(self, f"mean_{i}")) / getattr(self, f"scale_{i}")
            if not smol:
                return self.policy.predict_action_chunk(batch)

            from lerobot.policies.smolvla.modeling_smolvla import make_att_2d_masks

            images, masks = self.policy.prepare_images(batch)
            model = self.policy.model
            prefix, padding, attention = model.embed_prefix(
                images, masks, inputs[-2], inputs[-1], state=self.policy.prepare_state(batch))
            _, cache = model.vlm_with_expert.forward(
                attention_mask=make_att_2d_masks(padding, attention),
                position_ids=torch.cumsum(padding, dim=1) - 1,
                inputs_embeds=[prefix, None], use_cache=True, past_key_values=None)
            return (padding, *(value for layer in cache.layers for value in (layer.keys, layer.values)))

    class DenoiseGraph(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.model = policy.model

        def forward(self, x, timestep, padding, *kv):
            from transformers import DynamicCache

            cache = DynamicCache()
            for layer in range(len(kv) // 2):
                cache.update(kv[2 * layer], kv[2 * layer + 1], layer)
            return x - self.model.denoise_step(padding, cache, x, timestep) / steps

    def sample(seed):
        generator = torch.Generator().manual_seed(seed)
        state = state_mean + torch.randn(len(names), generator=generator) * state_scale
        images = [torch.rand((3, cam["height"], cam["width"]), generator=generator) for cam in cameras]
        task = "Pick up the cube." if seed == 7 else "Move the cube into the basket."
        raw = {STATE: state, **{reverse_mapping.get(k, k): image for k, image in zip(image_keys, images)}}
        if smol:
            raw["task"] = task
        processed = pre(raw)
        inputs = ((state - state_mean).div(state_scale)[None], *(image[None] for image in images))
        noise = None
        if smol:
            tokens = tokenizer.encode(task + "\n")
            ids = torch.tensor([tokens.ids])
            mask = torch.tensor([tokens.attention_mask], dtype=processed[MASK].dtype)
            torch.testing.assert_close(ids, processed[TOKENS])
            torch.testing.assert_close(mask, processed[MASK])
            inputs += (ids, mask)
            noise = torch.randn((1, config.chunk_size, config.max_action_dim), generator=generator)
        return inputs, processed, noise

    def session(graph):
        return ort.InferenceSession(str(folder / graph["file"]), providers=["CPUExecutionProvider"])

    def run(session, values):
        return session.run(None, dict(zip((i.name for i in session.get_inputs()), values, strict=True)))

    with torch.no_grad():
        inputs, _, noise = sample(7)
        input_names = ["state", *(f"image_{camera['key']}" for camera in cameras)]
        obs = ObservationGraph()
        if smol:
            prefix = obs(*inputs)
            cache_names = ["prefix_padding", *(f"prefix_kv_{i}" for i in range(len(prefix) - 1))]
            from transformers.models.smolvlm import modeling_smolvlm

            # Trace the same padding mask with tensor operations. The HF helper branches on
            # Python shape/types, which misidentifies scalar dimensions under TorchScript.
            def vision_mask(config, inputs_embeds, attention_mask):
                if attention_mask is None:
                    return None
                return torch.where(attention_mask[:, None, None, :], 0.0,
                                   torch.finfo(inputs_embeds.dtype).min).to(inputs_embeds.dtype)

            def vision_embeddings(module, pixel_values, patch_attention_mask):
                # LeRobot always supplies full images to the vision transformer. With every
                # patch valid, the position grid needs no advanced-index ScatterND assignment.
                patches = module.patch_embedding(pixel_values).flatten(2).transpose(1, 2)
                h, w = patch_attention_mask.shape[1:]
                side = module.num_patches_per_side
                boundaries = torch.arange(1 / side, 1.0, 1 / side)
                rows = torch.bucketize(torch.arange(h, dtype=torch.float32) * (1.0 / h), boundaries, right=True)
                cols = torch.bucketize(torch.arange(w, dtype=torch.float32) * (1.0 / w), boundaries, right=True)
                positions = (rows[:, None] * side + cols[None, :]).reshape(1, -1)
                return patches + module.position_embedding(positions)

            cumsum, sum_values = torch.cumsum, torch.sum

            def onnx_cumsum(values, *args, **kwargs):
                return cumsum(values.long() if values.dtype == torch.bool else values, *args, **kwargs)

            def onnx_sum(values, *args, **kwargs):
                return sum_values(values.long() if values.dtype == torch.bool else values, *args, **kwargs)

            # ONNX reductions require an explicit cast for the boolean masks.
            with (patch.object(torch, "cumsum", onnx_cumsum), patch.object(torch, "sum", onnx_sum)):
                with (patch.object(modeling_smolvlm, "create_bidirectional_mask", vision_mask),
                      patch.object(modeling_smolvlm.SmolVLMVisionEmbeddings, "forward", vision_embeddings)):
                    encoder = export_graph(
                        obs, inputs, input_names + ["input_ids", "attention_mask"], cache_names, folder, "encoder")
                denoiser = export_graph(DenoiseGraph(), (noise, torch.ones(1), *prefix),
                                        ["sample", "timestep", *cache_names], ["next_sample"], folder, "denoise")
            graphs = {"encoder": encoder, "denoise": denoiser}
        else:
            graphs = {"main": export_graph(obs, inputs, input_names, ["actions"], folder, "policy")}

        sessions = {key: session(graph) for key, graph in graphs.items()}
        for key, inference in sessions.items():
            if [i.name for i in inference.get_inputs()] != list(graphs[key]["inputs"]):
                raise ValueError(f"ONNX export changed required inputs for {key}")
        parity = []
        for seed in PARITY_SEEDS:
            inputs, batch, noise = sample(seed)
            tensor_inputs = [value.numpy() for value in inputs]
            if smol:
                prefix = run(sessions["encoder"], tensor_inputs)
                prediction = noise.numpy()
                for i in range(steps):
                    prediction, = run(sessions["denoise"], [prediction, np.array([1 - i / steps], dtype=np.float32), *prefix])
                prediction = prediction[..., :len(names)]
                expected = policy.predict_action_chunk(batch, noise=noise)
            else:
                prediction, = run(sessions["main"], tensor_inputs)
                expected = policy.predict_action_chunk(batch)
            if prediction.shape != (1, config.chunk_size, len(names)) or not np.isfinite(prediction).all():
                raise ValueError("Invalid ONNX action shape or nonfinite action")
            deployed = prediction * action_scale.numpy() + action_mean.numpy()
            reference = post(expected).float().cpu().numpy()
            error = np.abs(deployed - reference)
            parity.append({"seed": seed, "max_abs_error": float(error.max()),
                           "within_tolerance": bool(np.all(error <= ATOL + RTOL * np.abs(reference)))})
            print(f"PyTorch/ONNX sample {seed}: max absolute error {error.max():.6g}")
        if not all(p["within_tolerance"] for p in parity):
            raise ParityError(parity)

    return {
        "schema": 3, "control_hz": control_hz, "id": args.id, "version": args.version, "family": args.family,
        "robot_id": args.robot_id, "uses_task": smol, "state_dim": len(names), "action_dim": len(names),
        "chunk_size": config.chunk_size, "exec_steps": args.exec_steps, "denoise_steps": steps, "cameras": cameras,
        "joint_map": {"state": names, "action": names}, "synergies": synergies,
        "normalization": {"state": {"mean": state_mean.tolist(), "std": state_scale.tolist()},
                          "action": {"mean": action_mean.tolist(), "std": action_scale.tolist()}},
        "joint_limits": limits, "joint_velocity_limits": velocities, "graphs": graphs,
        "sha256": {file.name: digest(file) for file in sorted(folder.iterdir()) if file.is_file()},
        "parity": {"rtol": RTOL, "atol": ATOL, "runtime": f"onnxruntime {ort.__version__} CPU", "samples": parity},
        **args.eval_provenance,
        **({"provider": args.provider} if args.provider else {}),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--run", type=identifier)
    source.add_argument("--checkpoint", type=Path)
    parser.add_argument("--family", required=True, choices=("act", "smolvla", "groot"))
    parser.add_argument("--robot-id", type=identifier, required=True)
    parser.add_argument("--sim-namespace", default="yellowarm_sim")
    parser.add_argument("--embodiment", type=Path)
    parser.add_argument("--action-space", help="Embodiment action space used by the training dataset")
    parser.add_argument("--id", type=identifier, required=True)
    parser.add_argument("--version", type=identifier, required=True)
    parser.add_argument("--out", required=True, type=Path, help="Destination bundle ZIP")
    parser.add_argument("--exec-steps", type=int, required=True)
    parser.add_argument("--provider", choices=("auto", "tensorrt", "cuda", "cpu"),
                        help="ONNX Runtime provider the robot-agent loads this bundle on (default: its ORT_PROVIDER)")
    parser.add_argument("--groot-base", type=Path, help="Folder with the base nvidia/GR00T-N1.7-3B weights (groot only)")
    parser.add_argument("--eval-result", type=Path, help="Verify exec_steps against an evaluation report")
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9_]+_sim", args.sim_namespace):
        parser.error("--sim-namespace must be a ROS simulation namespace ending in _sim")
    try:
        args.eval_provenance = evaluation_provenance(args.eval_result, args.exec_steps)
        checkpoint = checkpoint_for(args)
        if args.out.exists():
            raise ValueError(f"Destination already exists: {args.out}")
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=args.out.parent) as tmp:
            folder = Path(tmp) / "bundle"
            folder.mkdir()
            manifest = export(args, checkpoint, folder)
            manifest.update(training_provenance(checkpoint))
            (folder / "manifest.json").write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n", encoding="utf-8")
            archive = Path(tmp) / "bundle.zip"
            with ZipFile(archive, "w", compression=ZIP_STORED) as zip_file:
                for file in sorted(folder.iterdir()):
                    zip_file.write(file, file.name)
            # Link into place without overwriting a concurrently exported version.
            try:
                os.link(archive, args.out)
            except OSError:
                # exFAT/FAT have no hard links; Windows rename also refuses an existing destination.
                if os.name != "nt" or args.out.exists():
                    raise
                os.rename(archive, args.out)
        print(f"Exported {args.robot_id}/{args.id}/{args.version} to {args.out}")
    except (OSError, ValueError, RuntimeError, AssertionError, ImportError, StopIteration, KeyError) as exc:
        parser.exit(1, f"Export failed: {exc}\n")


if __name__ == "__main__":
    main()

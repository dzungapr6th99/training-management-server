"""Export a TurboVLA checkpoint (turbovla_policy.py) as a robot-agent ONNX bundle (schema 3, family `turbovla`).

Run with the TurboVLA Python (STUDIO_TURBOVLA_PYTHON):

    python export_turbovla_bundle.py --checkpoint <pretrained_model> --robot-id franka_fr3 --sim-namespace franka_sim \
        --embodiment robot-resource/franka_fr3/embodiment.yaml --id <profile> --version <v> --out <bundle.zip> \
        --exec-steps 16

One graph `main`: state (normalised by the robot-agent), one 256x256 RGB image in 0..1 per camera, the instruction's
BERT `input_ids` / `attention_mask` (the robot-agent tokenises with the bundled tokenizer.json) -> `actions` [1, 16, 8]
in [-1, 1] (the manifest's action mean / std undo TurboVLA's min-max scaling).

The frozen BERT is not in the graph. TurboVLA feeds it GroundingDINO's sub-sentence masks: a token attends only to
tokens of its own sub-sentence (split at [CLS] [SEP] . ?) with positions restarting at 0 per sub-sentence. For an
instruction without "." or "?" (every task of the shelf tasks) each token is its own sub-sentence of length one at
position 0, so BERT's output for a token depends on its id alone. The export computes BERT + the text projection once
for the whole vocabulary and the graph gathers rows from that table; the instruction is refused at export when a
training task has a "." or "?" inside. The parity check runs the real path (BERT with those masks) against the graph.

A checkpoint trained on whole-sentence text (`sub_sentence_present: false`, e.g. stage-2 grounding runs) gives each
token features that depend on the whole instruction, so no table is possible: BERT + the projection go into the graph
(~110 M more parameters), with the same inputs and outputs.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_STORED, ZipFile

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import turbovla_policy as tp  # noqa: E402
from export_bundle import identifier, joint_configuration  # noqa: E402

RTOL = 1e-3
ATOL = 1e-3  # ViT-B + fusion in fp32 on two CPU runtimes; ACT / SmolVLA use 1e-4 (much smaller graphs)
PARITY_SEEDS = (7, 31, 53)
SHORT_TASK = "pick the red box"  # a token length unlike the training tasks: catches a sequence length baked into the graph
IMAGE_MEAN = tp.MEAN
IMAGE_STD = tp.STD
VOCAB_BATCH = 2048


def digest(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def text_table(model) -> torch.Tensor:
    """[vocab, hidden] = text_projection(BERT(token alone, position 0, self-attention only)) for every token id."""
    enc = model.text_encoder
    bert = enc.bert
    vocab = enc.tokenizer.vocab_size
    rows = []
    with torch.no_grad():
        for start in range(0, vocab, VOCAB_BATCH):
            ids = torch.arange(start, min(vocab, start + VOCAB_BATCH))[:, None]
            out = bert(input_ids=ids, attention_mask=torch.ones((len(ids), 1, 1), dtype=torch.bool),
                       token_type_ids=torch.zeros_like(ids), position_ids=torch.zeros_like(ids))
            hidden = out.last_hidden_state.to(dtype=enc.text_projection.weight.dtype)
            rows.append(enc.text_projection(hidden)[:, 0])
    return torch.cat(rows)


class Graph(torch.nn.Module):
    def __init__(self, model, table: torch.Tensor | None, views: int):
        """`table`: the per-token BERT table (sub-sentence masks); None runs BERT in the graph (whole-sentence text)."""
        super().__init__()
        self.model = model
        self.views = views
        self.register_buffer("table", table if table is not None else torch.zeros(0))
        self.in_graph_bert = table is None
        self.register_buffer("mean", torch.tensor(IMAGE_MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(IMAGE_STD).view(1, 3, 1, 1))

    def forward(self, state, *inputs):
        images, input_ids, attention_mask = inputs[: self.views], inputs[-2], inputs[-1]
        pixel = torch.stack([(image - self.mean) / self.std for image in images], dim=1)  # [1, V, 3, H, W]
        if self.in_graph_bert:  # whole sentence: a token's features depend on its neighbours, no table possible
            enc = self.model.text_encoder
            # [1, L, L] mask: the BERT wrapper turns it into BERT's additive 4-D mask; transformers 5 cannot trace its
            # own 2-D -> 4-D mask builder
            square = attention_mask[:, None, :].expand(-1, input_ids.shape[1], -1)
            hidden = enc.bert(input_ids=input_ids, attention_mask=square,
                              token_type_ids=torch.zeros_like(input_ids)).last_hidden_state
            text = enc.text_projection(hidden.to(dtype=enc.text_projection.weight.dtype))
        else:
            text = self.table[input_ids]  # [1, L, hidden]
        padding = attention_mask == 0
        order = torch.arange(input_ids.shape[1], device=input_ids.device)
        self_only = (order[:, None] == order[None, :])[None]  # every token its own sub-sentence
        visual = self.model.encode_vision(pixel)
        visual, text = self.model.vision_language_interaction(
            visual_tokens=visual, text_tokens=text, text_key_padding_mask=padding, text_self_attention_masks=self_only)
        condition = torch.cat([visual, text], dim=1)
        return self.model.action_head(condition, state).clamp(-1.0, 1.0)


def tensorrt_friendly(model, size: int) -> None:
    """Rewrite two spots the exporter turns into `If` nodes without output shapes, which ONNX Runtime's TensorRT EP
    refuses ("... If_output_0 has no shape specified"). Same maths; the parity check compares against the unpatched
    model.

    - DINOv3 RoPE: cos / sin depend only on the image size (fixed here), but `angles.tile(2)` on traced shapes exports
      as If. They become constants.
    - nn.MultiheadAttention (text layers, action-head decoder): the stock function squeezes a dim the exporter cannot
      prove is 1 (If) and bakes the traced instruction length into its views. A plain implementation replaces it.
    """
    import torch.nn.functional as F
    from transformers.models.dinov3_vit.modeling_dinov3_vit import DINOv3ViTRopePositionEmbedding

    for mod in model.modules():
        if isinstance(mod, DINOv3ViTRopePositionEmbedding):
            with torch.no_grad():
                cos, sin = mod(torch.zeros(1, 3, size, size))
            mod.register_buffer("fixed_cos", cos, persistent=False)
            mod.register_buffer("fixed_sin", sin, persistent=False)
            mod.forward = lambda pixel_values, m=mod: (m.fixed_cos, m.fixed_sin)

    import math

    def attention(query, key, value, embed_dim_to_check, num_heads, in_proj_weight, in_proj_bias, bias_k, bias_v,
                  add_zero_attn, dropout_p, out_proj_weight, out_proj_bias, training=True, key_padding_mask=None,
                  need_weights=True, attn_mask=None, use_separate_proj_weight=False, q_proj_weight=None,
                  k_proj_weight=None, v_proj_weight=None, static_k=None, static_v=None, average_attn_weights=True,
                  is_causal=False):
        """Eval-mode nn.MultiheadAttention (sequence-first) with reshapes that keep the instruction length dynamic:
        the stock function bakes the traced length into its views and squeezes a dim it cannot prove is 1."""
        if (training and dropout_p > 0) or bias_k is not None or bias_v is not None or add_zero_attn                 or use_separate_proj_weight or static_k is not None or static_v is not None or is_causal:
            raise ValueError("TurboVLA export: unsupported nn.MultiheadAttention option")
        head = embed_dim_to_check // num_heads
        w_q, w_k, w_v = in_proj_weight.chunk(3)
        b_q, b_k, b_v = (None, None, None) if in_proj_bias is None else in_proj_bias.chunk(3)

        def split(x, w, b):  # (L, B, E) -> (B, H, L, D)
            return F.linear(x, w, b).unflatten(-1, (num_heads, head)).permute(1, 2, 0, 3)

        q, k, v = split(query, w_q, b_q), split(key, w_k, b_k), split(value, w_v, b_v)
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(head)  # (B, H, L, S)
        if attn_mask is not None:
            mask = attn_mask if attn_mask.dim() == 2 else attn_mask.unflatten(0, (-1, num_heads))  # (B*H,L,S) like F.mha
            scores = scores.masked_fill(mask, float("-inf")) if mask.dtype == torch.bool else scores + mask
        if key_padding_mask is not None:
            pad = key_padding_mask[:, None, None, :]
            scores = scores.masked_fill(pad, float("-inf")) if pad.dtype == torch.bool else scores + pad
        out = torch.matmul(scores.softmax(-1), v).permute(2, 0, 1, 3).flatten(2)  # (L, B, E)
        return F.linear(out, out_proj_weight, out_proj_bias), None

    F.multi_head_attention_forward = attention


def check_instructions(model, tasks: list[str]) -> None:
    enc = model.text_encoder
    inner = set(enc.special_tokens) - {enc.tokenizer.cls_token_id, enc.tokenizer.sep_token_id}
    for task in tasks:
        ids = enc.tokenizer(task)["input_ids"]
        if any(i in inner for i in ids[1:-1]):
            raise ValueError(f"instruction has a sub-sentence break ('.' or '?'), not exportable as a table: {task!r}")


def export(args) -> None:
    checkpoint = Path(args.checkpoint).expanduser().resolve()
    model, cfg = tp.load_policy(checkpoint, args.weights_dir, device="cpu")
    model = model.float().eval()
    if hasattr(model.vision_encoder, "set_compute_precision"):
        model.vision_encoder.set_compute_precision("fp32")
    tcfg = model.text_encoder.config
    if tcfg.padding_length is not None or tcfg.zero_padded_tokens \
            or getattr(tcfg, "padding_length_by_instruction", None):
        raise ValueError("only TurboVLA with longest padding and no zero padding is exportable")
    tasks = list(cfg.get("tasks") or [])
    if len(tasks) == 1:
        raise ValueError("a single-task checkpoint ignores the instruction; export it with that instruction baked in "
                         "(not implemented)")
    if tcfg.sub_sentence_present:
        check_instructions(model, tasks)

    embodiment_id, control_hz, names, synergies, limits, velocities = joint_configuration(args)
    if synergies:
        raise ValueError("TurboVLA export supports plain joint action spaces only")
    feats = cfg["input_features"]
    state_dim = feats["observation.state"]["shape"][0]
    action_dim = cfg["output_features"]["action"]["shape"][0]
    if state_dim != len(names) or action_dim != len(names):
        raise ValueError(f"checkpoint state / action dims {state_dim} / {action_dim} differ from the robot's {len(names)}")
    image_keys = [k for k in feats if k.startswith("observation.images.")]
    size = int(cfg["image_size"])
    horizon = int(cfg["chunk_size"])
    if not 1 <= args.exec_steps <= min(horizon, int(cfg["n_action_steps"])):
        raise ValueError("--exec-steps exceeds the checkpoint action horizon")
    cameras = [{"key": identifier(k.removeprefix("observation.images.")),
                "topic": f"/{args.sim_namespace}/{k.removeprefix('observation.images.')}/image_raw",
                "width": size, "height": size} for k in image_keys]

    n = cfg["normalization"]
    s_mean, s_std = np.asarray(n["state_mean"], np.float64), np.asarray(n["state_std"], np.float64) + 1e-6
    a_min, a_max = np.asarray(n["action_min"], np.float64), np.asarray(n["action_max"], np.float64)
    a_half = (a_max - a_min + 1e-6) / 2  # TurboVLA's unaction: (p + 1) / 2 * (hi - lo + 1e-6) + lo = p * half + lo + half
    a_mid = a_min + a_half

    if tcfg.sub_sentence_present:
        print(f"[turbovla-export] building the BERT table ({model.text_encoder.tokenizer.vocab_size} tokens)...",
              flush=True)
        table = text_table(model)
    else:
        print("[turbovla-export] whole-sentence text: BERT goes into the graph", flush=True)
        table = None
    graph = Graph(model, table, len(cameras)).eval()

    with TemporaryDirectory(dir=args.out.parent) as tmp:
        folder = Path(tmp) / "bundle"
        folder.mkdir()
        tokenizer_json = Path(model.text_encoder.config.model_name_or_path) / "tokenizer.json"
        shutil.copyfile(tokenizer_json, folder / "tokenizer.json")
        input_names = ["state", *(f"image_{c['key']}" for c in cameras), "input_ids", "attention_mask"]

        def sample(seed: int, task: str):
            g = torch.Generator().manual_seed(seed)
            raw_state = torch.as_tensor(s_mean, dtype=torch.float32) + torch.randn(state_dim, generator=g) * torch.as_tensor(
                s_std, dtype=torch.float32)
            images = [torch.rand((1, 3, size, size), generator=g) for _ in cameras]
            tok = model.text_encoder.tokenizer(task)
            ids = torch.tensor([tok["input_ids"]])
            mask = torch.tensor([tok["attention_mask"]])
            state = ((raw_state - torch.as_tensor(s_mean, dtype=torch.float32))
                     / torch.as_tensor(s_std, dtype=torch.float32))[None]
            return raw_state, state, images, ids, mask

        # references first, from the unpatched checkpoint (BERT with GroundingDINO masks, ImageNet normalisation)
        references = []
        for seed, task in zip(PARITY_SEEDS, (tasks[0], tasks[-1], SHORT_TASK), strict=True):
            _, s_in, ims, i_in, m_in = sample(seed, task)
            pixel = torch.stack([(im[0] - torch.tensor(IMAGE_MEAN).view(3, 1, 1)) / torch.tensor(IMAGE_STD).view(3, 1, 1)
                                 for im in ims])[None]
            with torch.no_grad():
                references.append((seed, task, s_in, ims, i_in, m_in,
                                   model([task], pixel, s_in).float().clamp(-1, 1)[0].numpy()))
        tensorrt_friendly(model, size)
        _, state, images, ids, mask = sample(PARITY_SEEDS[0], tasks[0])
        # nn.MultiheadAttention's eval fast path (aten::_native_multi_head_attention) has no ONNX export; same maths
        torch.backends.mha.set_fastpath_enabled(False)
        with torch.no_grad():
            torch.onnx.export(graph, (state, *images, ids, mask), str(folder / "policy.onnx"), input_names=input_names,
                              output_names=["actions"], opset_version=17, dynamo=False,
                              # folding turns the instruction length into a constant (Reshape to the export length)
                              do_constant_folding=False,
                              dynamic_axes={"input_ids": {1: "tokens"}, "attention_mask": {1: "tokens"}})
        data = folder / "policy.onnx.data"
        import onnx
        import onnxruntime as ort

        proto = onnx.load(str(folder / "policy.onnx"))
        if proto.ByteSize() > 1_900_000_000:
            raise ValueError("graph too large for one ONNX file")
        branches = [node.name for node in proto.graph.node if node.op_type == "If"]
        if branches:  # TensorRT EP refuses If outputs without a shape (see tensorrt_friendly)
            raise ValueError(f"graph still has {len(branches)} If nodes, e.g. {branches[:3]}")
        if data.exists():
            raise ValueError("unexpected external data file")
        session = ort.InferenceSession(str(folder / "policy.onnx"), providers=["CPUExecutionProvider"])
        parity = []
        for seed, task, state, images, ids, mask, reference in references:
            feed = dict(zip((i.name for i in session.get_inputs()),
                            [state.numpy(), *(im.numpy() for im in images), ids.numpy(), mask.numpy()], strict=True))
            deployed = session.run(None, feed)[0][0]
            error = np.abs(deployed - reference)
            ok = bool(np.all(error <= ATOL + RTOL * np.abs(reference)))
            parity.append({"seed": seed, "max_abs_error": float(error.max()), "within_tolerance": ok})
            print(f"[turbovla-export] PyTorch/ONNX sample {seed} ({task!r}): max abs error {error.max():.3g}", flush=True)
        if not all(p["within_tolerance"] for p in parity):
            raise ValueError(f"ONNX differs from PyTorch beyond rtol {RTOL} / atol {ATOL}: {parity}")

        manifest = {
            "schema": 3, "control_hz": control_hz, "id": args.id, "version": args.version, "family": "turbovla",
            "robot_id": args.robot_id, "uses_task": True, "state_dim": state_dim, "action_dim": action_dim,
            "chunk_size": horizon, "exec_steps": args.exec_steps, "denoise_steps": 0, "cameras": cameras,
            "joint_map": {"state": names, "action": names}, "synergies": {},
            "normalization": {"state": {"mean": s_mean.tolist(), "std": s_std.tolist()},
                              "action": {"mean": a_mid.tolist(), "std": a_half.tolist()}},
            "joint_limits": limits, "joint_velocity_limits": velocities,
            "graphs": {"main": {"file": "policy.onnx", "inputs": {k: k for k in input_names},
                                "outputs": {"actions": "actions"}}},
            "sha256": {f.name: digest(f) for f in sorted(folder.iterdir()) if f.is_file()},
            "parity": {"rtol": RTOL, "atol": ATOL, "runtime": f"onnxruntime {ort.__version__} CPU", "samples": parity},
            **({"provider": args.provider} if args.provider else {}),
        }
        (folder / "manifest.json").write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        archive = Path(tmp) / "bundle.zip"
        with ZipFile(archive, "w", compression=ZIP_STORED) as z:
            for f in sorted(folder.iterdir()):
                z.write(f, f.name)
        archive.replace(args.out)
    print(f"Exported {args.robot_id}/{args.id}/{args.version} ({embodiment_id}) to {args.out}", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--weights-dir", default=None, help="encoder weights (default: the checkpoint's or STUDIO_TURBOVLA_WEIGHTS)")
    p.add_argument("--robot-id", type=identifier, required=True)
    p.add_argument("--sim-namespace", default="franka_sim")
    p.add_argument("--embodiment", type=Path, required=True)
    p.add_argument("--action-space", default=None)
    p.add_argument("--id", type=identifier, required=True)
    p.add_argument("--version", type=identifier, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--exec-steps", type=int, required=True)
    # TensorRT rebuilds its engine for each new instruction length (~1 min on Orin): CUDA until inputs are padded
    p.add_argument("--provider", choices=("auto", "tensorrt", "cuda", "cpu"), default="cuda",
                   help="ONNX Runtime provider the robot-agent loads this bundle on (default: cuda)")
    args = p.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9_]+_sim", args.sim_namespace):
        p.error("--sim-namespace must be a ROS simulation namespace ending in _sim")
    if args.out.exists():
        p.error(f"Destination already exists: {args.out}")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    try:
        export(args)
    except (OSError, ValueError, RuntimeError, KeyError) as exc:
        p.exit(1, f"Export failed: {exc}\n")


if __name__ == "__main__":
    tp.relaunch_if_needed([str(Path(__file__).resolve()), *sys.argv[1:]])  # job web chạy bằng Python train thường
    main()

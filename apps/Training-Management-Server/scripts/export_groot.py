"""Export a LeRobot GR00T N1.7 checkpoint to the ONNX graphs of a robot-agent bundle (called by export_bundle.py).

Graphs (all float32, fixed camera size, batch 1; weights >2 GB are stored in `<graph>.onnx.data` next to the graph):

  encoder  state[1,D] raw joint positions, image_<camera>[1,3,H,W] floats in 0..1, task_ids[1,T] (T dynamic)
           -> vl_embeds, state_features, image_mask, attn_mask
           In-graph: uint8 quantisation, 0.95 centre crop and cv2 INTER_AREA resize, Qwen3-VL patchify, vision tower,
           prompt = prefix_ids + task_ids + suffix_ids (image tokens expanded), M-RoPE positions, 16 LLM layers with
           DeepStack, vlln and the VL self-attention block, min-max state normalisation (+clip, zero-range handling), zero-pad to max_state_dim and the
           state encoder of the checkpoint's embodiment (the category tables are sliced to that one embodiment).
  denoise  sample[1,H,A], timestep[1] int64, vl_embeds, state_features, image_mask, attn_mask -> next_sample
           One flow-matching Euler step (the runtime loops `denoise_steps` times from Gaussian noise).
  decode   sample[1,H,A] -> actions[1,H,D]: slice to D, clip to [-1, 1], inverse min-max in real units.

Because normalisation lives in the graphs, the manifest carries identity normalisation (mean 0, std 1) for state and action.
`groot.json` has what a runtime needs around the graphs; `tokenizer.json` is the Cosmos-Reason2 tokenizer used for the task text.

Every export is checked twice with onnxruntime, using the same noise:
  1. against the same PyTorch model fed the pixels the graph itself produces: must match within RTOL/ATOL (graph correctness);
  2. against the untouched LeRobot pipeline (pre-processor, GrootPolicy.predict_action_chunk, post-processor): must stay within
     PIPELINE_TOL of each joint's action range. cv2's uint8 INTER_AREA rounds differently from "float matrix, then round" on
     ~12% of the resized pixels (always by one 8-bit level), which is the only source of this difference."""
from __future__ import annotations

import gc
import hashlib
import json
import sys
from pathlib import Path

RTOL = 1e-3
ATOL = 1e-4
PIPELINE_TOL = 0.01   # of each joint's action range, against the untouched LeRobot pipeline
STATE = "observation.state"
ACTION = "action"
IMAGE_PREFIX = "observation.images."
CAMERA_ALIASES = {"base_0_rgb": "camera1", "left_wrist_0_rgb": "camera2", "right_wrist_0_rgb": "camera3"}
MAX_TASK_TOKENS = 256
BASE_REPO = "nvidia/GR00T-N1.7-3B"


class Unsupported(ValueError):
    """The checkpoint uses a GR00T option this exporter does not reproduce in ONNX."""


def _digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def resolve_base(configured, override):
    """Local folder of the base GR00T weights: --groot-base, the path in config.json, or the offline HF cache."""
    for candidate in (override, configured):
        if candidate and Path(candidate).is_dir():
            return str(candidate)
    try:
        from huggingface_hub import snapshot_download

        return snapshot_download(BASE_REPO, local_files_only=True)
    except Exception as exc:  # noqa: BLE001
        raise ValueError(f"Base weights not found at {configured!r}; pass --groot-base <folder of {BASE_REPO}>") from exc


def export_groot(args, checkpoint, folder, ctx, cfg):
    """`ctx` holds control_hz, names, synergies, limits and velocities from the robot embodiment (see export_bundle)."""
    import numpy as np
    import torch
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.policies.factory import get_policy_class, make_pre_post_processors

    try:  # torch's dynamo exporter prints emoji; a cp1252 console would abort the export
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass
    names = ctx["names"]
    dim = len(names)
    if cfg.get("use_relative_actions") or cfg.get("action_decode_transform"):
        raise Unsupported("Relative-action or action-decode-transform GR00T checkpoints are not supported")
    if ctx["synergies"]:
        raise Unsupported("GR00T export does not support grasp synergy channels")

    config = PreTrainedConfig.from_pretrained(checkpoint)
    config.device = "cpu"
    config.use_bf16 = False
    config.use_flash_attention = False
    config.base_model_path = resolve_base(getattr(config, "base_model_path", None), getattr(args, "groot_base", None))
    policy = get_policy_class("groot").from_pretrained(checkpoint, config=config).to(device="cpu", dtype=torch.float32).eval()
    policy.requires_grad_(False)
    pre, post = make_pre_post_processors(config, pretrained_path=str(checkpoint),
                                        preprocessor_overrides={"device_processor": {"device": "cpu"}})
    steps = {type(s).__name__: s for s in (*pre.steps, *post.steps)}
    try:
        pack, vlm, unpack = (steps["GrootN17PackInputsStep"], steps["GrootN17VLMEncodeStep"],
                             steps["GrootActionUnpackUnnormalizeStep"])
    except KeyError as exc:
        raise Unsupported(f"Unexpected GR00T processor pipeline (missing {exc})") from exc
    if not (vlm.use_albumentations and not vlm.letter_box_transform and pack.normalize_min_max
            and unpack.normalize_min_max and not unpack.libero_gripper_action
            and pack.video_horizon in (None, 1) and pack.state_horizon == 1):
        raise Unsupported("Only the albumentations image path, min-max normalisation and a single frame are supported")

    model = policy._groot_model
    bb, head = model.backbone, model.action_head
    inner = bb.model.model
    mcfg = model.config
    horizon, adim = head.action_horizon, head.action_dim
    denoise_steps = int(head.num_inference_timesteps)
    emb_id = int(pack.embodiment_mapping.get(pack.embodiment_tag, 0))   # same fallback as GrootN17PackInputsStep

    # ---- cameras, in the order the model was trained with
    probe = {f"{IMAGE_PREFIX}{k.removeprefix(IMAGE_PREFIX)}": None for k in config.image_features}
    image_keys = pack._ordered_image_keys(probe)
    cameras = []
    for key in image_keys:
        raw = key.removeprefix(IMAGE_PREFIX)
        name = CAMERA_ALIASES.get(raw, raw)
        channels, h, w = cfg["input_features"][key]["shape"]
        # Square frames at the VLM edge, or larger ones the graph first shrinks to it (cv2 INTER_AREA, as LeRobot does).
        if channels != 3 or h != w or h < vlm.shortest_image_edge:
            raise Unsupported(f"Camera {key} must be square with side >= {vlm.shortest_image_edge} (got {h}x{w})")
        cameras.append({"key": name, "topic": f"/{args.sim_namespace}/{name}/image_raw", "width": w, "height": h})
    cam = cameras[0]["height"]                 # camera frame side the runtime feeds the encoder
    side = int(vlm.shortest_image_edge)        # side after LeRobot's shortest-edge resize, what the VLM sees
    if not all(c["height"] == cam for c in cameras):
        raise Unsupported("All GR00T cameras must have the same size")

    # ---- reference samples through the unmodified LeRobot pipeline
    def sample(seed):
        g = torch.Generator().manual_seed(seed)
        lo = torch.as_tensor(pack.stats[STATE]["min"], dtype=torch.float32).flatten()
        hi = torch.as_tensor(pack.stats[STATE]["max"], dtype=torch.float32).flatten()
        state = lo + torch.rand(dim, generator=g) * (hi - lo)
        # Cameras deliver uint8 frames, which the runtime turns into k/255 floats; use the same here.
        images = [torch.randint(0, 256, (3, cam, cam), generator=g).float() / 255.0 for _ in cameras]
        task = ("Pick up the cube." if seed % 2 else "Move the box, then put it on the pallet!")
        raw = {STATE: state, **{k: im for k, im in zip(image_keys, images)}, "task": task}
        return state, images, task, raw

    refs = []
    with torch.no_grad():
        for seed in (7, 31):
            state, images, task, raw = sample(seed)
            batch = pre(raw)
            torch.manual_seed(seed)
            expected = post(policy.predict_action_chunk(batch)).float().numpy()
            refs.append({"seed": seed, "state": state, "images": images, "task": task, "batch": batch, "expected": expected})
    print(f"Reference chunks computed: {expected.shape}", flush=True)

    # ---- prompt layout: prefix_ids + tokenised task + suffix_ids, with constant M-RoPE positions for the prefix
    proc = vlm.proc
    tok = proc.tokenizer
    image_token_id = int(bb.model.config.image_token_id)
    patch, merge = proc.image_processor.patch_size, proc.image_processor.merge_size
    grid_side = side // patch
    if side % (patch * merge):
        raise Unsupported(f"Camera size {side} must be a multiple of {patch * merge}")
    ncam = len(cameras)
    grid = torch.tensor([[1, grid_side, grid_side]] * ncam)

    def prompt_ids(text):
        conv = [{"role": "user", "content": [*({"type": "image"} for _ in cameras), {"type": "text", "text": text}]}]
        rendered = proc.apply_chat_template(conv, tokenize=False, add_generation_prompt=False)
        blank = [np.zeros((side, side, 3), dtype=np.uint8)] * ncam
        return proc(text=[rendered], images=blank, return_tensors="pt")

    def formal(text):
        if not pack.formalize_language:
            return text
        return "".join(c for c in text.lower() if c.isalnum() or c.isspace() or c == "_")

    a, b = prompt_ids("alpha"), prompt_ids("beta gamma delta epsilon")
    ia, ib = a["input_ids"][0].tolist(), b["input_ids"][0].tolist()
    p = next(i for i, (x, y) in enumerate(zip(ia, ib)) if x != y)
    q = next(i for i, (x, y) in enumerate(zip(reversed(ia), reversed(ib))) if x != y)
    prefix_ids, suffix_ids = ia[:p], (ia[len(ia) - q:] if q else [])
    for text in ("alpha", "beta gamma delta epsilon", "pick up the red cube and place it on the plate"):
        got = prompt_ids(text)["input_ids"][0].tolist()
        want = prefix_ids + tok(text, add_special_tokens=False)["input_ids"] + suffix_ids
        if got != want:
            raise ValueError("Cannot express the chat prompt as prefix + task tokens + suffix")

    def positions(enc):
        return inner.compute_3d_position_ids(input_ids=enc["input_ids"], image_grid_thw=enc["image_grid_thw"],
                                             video_grid_thw=None, inputs_embeds=None,
                                             attention_mask=enc["attention_mask"], past_key_values=None,
                                             mm_token_type_ids=enc["mm_token_type_ids"])

    pos_a = positions(a)
    prefix_pos = pos_a[:, :, :p].clone()
    pos_start = int(prefix_pos.max()) + 1
    for enc in (a, b, prompt_ids("pick up the red cube and place it on the plate")):
        n = enc["input_ids"].shape[1] - p
        mine = torch.cat([prefix_pos, (pos_start + torch.arange(n)).view(1, 1, -1).expand(prefix_pos.shape[0], 1, -1)], dim=2)
        if not torch.equal(mine, positions(enc)):
            raise ValueError("Text M-RoPE positions are not a plain continuation of the image positions")

    # ---- modules
    import torch.nn.functional as F
    from transformers.models.qwen3_vl import modeling_qwen3_vl as M

    def inv_area_matrix(src, dst):
        import cv2

        return torch.from_numpy(cv2.resize(np.eye(src, dtype=np.float32), (src, dst), interpolation=cv2.INTER_AREA))

    crop = int(side * vlm.crop_fraction) if vlm.crop_fraction and 0 < vlm.crop_fraction < 1 else side
    top = max(0, (side - crop) // 2)
    mean_, std_ = proc.image_processor.image_mean, proc.image_processor.image_std
    if len(set(mean_)) != 1 or len(set(std_)) != 1:
        raise Unsupported("Per-channel image normalisation is not supported")
    tp = proc.image_processor.temporal_patch_size

    class ImagePrep(torch.nn.Module):
        """float 0..1 image -> Qwen3-VL patches, reproducing the albumentations eval transform and the Qwen processor."""

        def __init__(self):
            super().__init__()
            self.register_buffer("wh", inv_area_matrix(crop, side))   # cv2 INTER_AREA is linear: out = Wh @ img @ Ww^T
            self.register_buffer("ww", inv_area_matrix(crop, side).t().contiguous())
            if cam != side:  # LeRobot first shrinks the frame's shortest edge to `side` (uint8 result)
                self.register_buffer("sh", inv_area_matrix(cam, side))
                self.register_buffer("sw", inv_area_matrix(cam, side).t().contiguous())

        def forward(self, x):
            u8 = torch.floor(x.clamp(0, 1) * 255.0)                 # uint8 cast truncates in the LeRobot pipeline
            if cam != side:
                u8 = torch.round(torch.matmul(torch.matmul(self.sh, u8), self.sw)).clamp(0, 255)
            c = u8[:, :, top:top + crop, top:top + crop]
            r = torch.round(torch.matmul(torch.matmul(self.wh, c), self.ww)).clamp(0, 255)
            n = (r * (1.0 / 255.0) - mean_[0]) / std_[0]
            frames = n.expand(tp, -1, -1, -1)                        # a single image is repeated over the temporal patch
            g = grid_side
            t = frames.reshape(1, tp, 3, g // merge, merge, patch, g // merge, merge, patch)
            return t.permute(0, 3, 6, 4, 7, 2, 1, 5, 8).reshape(g * g, 3 * tp * patch * patch)

    lengths = [grid_side * grid_side] * ncam

    def vision_attention(self, hidden_states, cu_seqlens=None, rotary_pos_emb=None, position_embeddings=None, **kw):
        n = hidden_states.shape[0]
        q, k, v = self.qkv(hidden_states).reshape(n, 3, self.num_heads, -1).permute(1, 0, 2, 3).unbind(0)
        cos, sin = position_embeddings
        q, k = M.apply_rotary_pos_emb_vision(q, k, cos, sin)
        q, k, v = (t.transpose(0, 1).unsqueeze(0) for t in (q, k, v))
        outs = [F.scaled_dot_product_attention(x, y, z, scale=self.scaling).transpose(1, 2)
                for x, y, z in zip(*(torch.split(t, lengths, dim=2) for t in (q, k, v)))]
        return self.proj(torch.cat(outs, dim=1).reshape(n, -1))

    class Encoder(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.preps = torch.nn.ModuleList([ImagePrep() for _ in cameras])
            self.visual, self.tm = inner.visual, inner.language_model
            with torch.no_grad():
                self.register_buffer("vpos", self.visual.fast_pos_embed_interpolate(grid))
                rot = self.visual.rot_pos_emb(grid)
            rot = rot.reshape(rot.shape[0], -1)
            emb = torch.cat((rot, rot), dim=-1)
            self.register_buffer("vcos", emb.cos())
            self.register_buffer("vsin", emb.sin())
            self.register_buffer("prefix", torch.tensor([prefix_ids]))
            self.register_buffer("suffix", torch.tensor([suffix_ids], dtype=torch.long).reshape(1, -1))
            self.register_buffer("prefix_pos", prefix_pos)
            stats = pack.stats[STATE]
            lo = torch.as_tensor(stats["min"], dtype=torch.float32).flatten()
            hi = torch.as_tensor(stats["max"], dtype=torch.float32).flatten()
            if lo.numel() != dim or hi.numel() != dim:
                raise ValueError("State statistics do not match the robot's joint count")
            self.register_buffer("lo", lo)
            self.register_buffer("hi", hi)
            self.register_buffer("emb_id", torch.zeros(1, dtype=torch.long))   # tables are sliced to one embodiment

        def forward(self, state, images, task_ids):
            vis = self.visual
            pixels = torch.cat([prep(img) for prep, img in zip(self.preps, images)], dim=0)
            x = vis.patch_embed(pixels) + self.vpos
            deep = []
            for i, blk in enumerate(vis.blocks):
                x = blk(x, cu_seqlens=None, position_embeddings=(self.vcos, self.vsin))
                if i in vis.deepstack_visual_indexes:
                    deep.append(vis.deepstack_merger_list[vis.deepstack_visual_indexes.index(i)](x))
            vision_embeds = vis.merger(x)

            ids = torch.cat([self.prefix, task_ids, self.suffix], dim=1)
            n_text = ids.shape[1] - self.prefix.shape[1]
            tail = (pos_start + torch.arange(n_text)).view(1, 1, -1).expand(self.prefix_pos.shape[0], 1, -1)
            position_ids = torch.cat([self.prefix_pos, tail], dim=2)
            mask = (ids == image_token_id).unsqueeze(-1)
            idx = (mask[..., 0].long().cumsum(-1) - 1).clamp(min=0)[0]
            tm = self.tm
            h = torch.where(mask, vision_embeds[idx].unsqueeze(0), tm.embed_tokens(ids))
            pe = tm.rotary_emb(h, position_ids)
            for i, layer in enumerate(tm.layers):
                h = layer(h, attention_mask=None, position_ids=None, past_key_values=None, position_embeddings=pe)
                if i < len(deep):
                    h = h + torch.where(mask, deep[i][idx].unsqueeze(0), torch.zeros_like(h))
            vl_embeds = head.vl_self_attention(head.vlln(h))   # process_backbone_output

            denom = self.hi - self.lo
            ok = denom != 0
            norm = torch.where(ok, 2 * (state - self.lo) / torch.where(ok, denom, torch.ones_like(denom)) - 1,
                               torch.zeros_like(state))
            if pack.clip_outliers:
                norm = norm.clamp(-1.0, 1.0)
            padded = F.pad(norm, (0, head.config.max_state_dim - dim)).unsqueeze(1)
            state_features = head.state_encoder(padded, self.emb_id)
            return vl_embeds, state_features, mask[..., 0], torch.ones_like(mask[..., 0])

    class Denoise(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("emb_id", torch.zeros(1, dtype=torch.long))

        def forward(self, sample, timestep, vl_embeds, state_features, image_mask, attn_mask):
            feats = head.action_encoder(sample, timestep, self.emb_id)
            if head.config.add_pos_embed:
                feats = feats + head.position_embedding(torch.arange(feats.shape[1])).unsqueeze(0)
            out = head.model(hidden_states=torch.cat((state_features, feats), dim=1), encoder_hidden_states=vl_embeds,
                             timestep=timestep, image_mask=image_mask, backbone_attention_mask=attn_mask)
            pred = head.action_decoder(out, self.emb_id)
            return sample + (1.0 / denoise_steps) * pred[:, -horizon:]

    a_stats = unpack.stats[ACTION]
    a_lo = torch.as_tensor(a_stats["min"], dtype=torch.float32).flatten()[:dim]
    a_hi = torch.as_tensor(a_stats["max"], dtype=torch.float32).flatten()[:dim]
    if a_lo.numel() != dim or a_hi.numel() != dim:
        raise ValueError("Action statistics do not match the robot's joint count")

    class Decode(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("lo", a_lo)
            self.register_buffer("hi", a_hi)

        def forward(self, sample):
            y = sample[..., :dim]
            if unpack.clip_normalized_action:
                y = y.clamp(-1.0, 1.0)
            denom = self.hi - self.lo
            ok = denom != 0
            return torch.where(ok, (y + 1.0) * 0.5 * torch.where(ok, denom, torch.ones_like(denom)) + self.lo, self.lo)

    # ---- check each hand-built stage against the LeRobot pipeline before exporting
    encoder_module, denoise_module, decode_module = Encoder().eval(), Denoise().eval(), Decode().eval()
    tokens = lambda text: torch.tensor([tok(formal(text), add_special_tokens=False)["input_ids"]])  # noqa: E731
    with torch.no_grad():
        for r in refs:
            mine = torch.cat([prep(img[None]) for prep, img in zip(encoder_module.preps, r["images"])], dim=0)
            ref_pixels = r["batch"]["pixel_values"].float()
            err = float((mine - ref_pixels).abs().max())
            share = float(((mine - ref_pixels).abs() > 1e-5).float().mean())
            print(f"Seed {r['seed']}: pixel_values max abs diff {err:.3g} ({share:.2%} of values differ)", flush=True)
            # cv2's uint8 INTER_AREA rounds differently from "float matrix, then round" on part of the upscaled pixels;
            # exactly one 8-bit level (1/127.5 after normalisation) is the known and accepted difference.
            if err > 1.01 * (1.0 / (255.0 * std_[0])) or share > 0.3:
                raise ValueError("In-graph image preprocessing does not reproduce the LeRobot/Qwen pipeline")
            ids = torch.cat([torch.tensor([prefix_ids]), tokens(r["task"]), torch.tensor([suffix_ids])], dim=1)
            if not torch.equal(ids, r["batch"]["input_ids"]):
                raise ValueError("Task tokenisation does not reproduce the LeRobot prompt")
            # Same model, but fed the pixels our graph produces: the ONNX graphs must match this one tightly.
            exact = dict(r["batch"])
            exact["pixel_values"] = mine.to(r["batch"]["pixel_values"].dtype)
            torch.manual_seed(r["seed"])
            r["expected_exact"] = post(policy.predict_action_chunk(exact)).float().numpy()

    # ---- slice the multi-embodiment tables to this robot's embodiment, then export
    for module in (head.state_encoder, head.action_encoder, head.action_decoder):
        for lin in (m for m in module.modules() if type(m).__name__ == "CategorySpecificLinear"):
            lin.W = torch.nn.Parameter(lin.W.data[emb_id:emb_id + 1].clone(), requires_grad=False)
            lin.b = torch.nn.Parameter(lin.b.data[emb_id:emb_id + 1].clone(), requires_grad=False)
    gc.collect()

    cam_names = [f"image_{c['key']}" for c in cameras]
    enc_inputs = ["state", *cam_names, "task_ids"]
    sample0 = refs[0]
    example = (sample0["state"][None], [im[None] for im in sample0["images"]], tokens(sample0["task"]))
    step = torch.export.Dim("task_tokens", min=1, max=MAX_TASK_TOKENS)
    seq = torch.export.Dim("seq", min=8, max=1024)
    with torch.no_grad(), _Patched(M, vision_attention):
        export(encoder_module, example, folder / "encoder.onnx", enc_inputs,
               ["vl_embeds", "state_features", "image_mask", "attn_mask"],
               dynamic_shapes={"state": None, "images": [None for _ in cameras], "task_ids": {1: step}})
        ve, sf, im, am = encoder_module(*example)
        noise0 = torch.randn(1, horizon, adim)
        export(denoise_module, (noise0, torch.tensor([0]), ve, sf, im, am), folder / "denoise.onnx",
               ["sample", "timestep", "vl_embeds", "state_features", "image_mask", "attn_mask"], ["next_sample"],
               dynamic_shapes={"sample": None, "timestep": None, "vl_embeds": {1: seq}, "state_features": None,
                               "image_mask": {1: seq}, "attn_mask": {1: seq}})
        export(decode_module, (noise0,), folder / "decode.onnx", ["sample"], ["actions"], dynamic_shapes=None)
    tok.backend_tokenizer.save(str(folder / "tokenizer.json"))
    runtime = {"formalize_language": bool(pack.formalize_language), "max_task_tokens": MAX_TASK_TOKENS,
               "prefix_ids": prefix_ids, "suffix_ids": suffix_ids, "image_token_id": image_token_id,
               "noise_shape": [1, horizon, adim], "denoise_steps": denoise_steps,
               "timesteps": [int(i / denoise_steps * mcfg.num_timestep_buckets) for i in range(denoise_steps)],
               "state_pad_dim": head.config.max_state_dim, "camera_order": [c["key"] for c in cameras],
               "embodiment_tag": pack.embodiment_tag, "embodiment_id": emb_id,
               "grid": [1, grid_side, grid_side], "crop": [crop, top]}
    (folder / "groot.json").write_text(json.dumps(runtime, indent=2) + "\n", encoding="utf-8")

    expected_all = [(r["seed"], r["state"], r["images"], r["task"], r["expected"], r["expected_exact"]) for r in refs]
    ranges = (a_hi - a_lo).numpy()
    encoder_module = denoise_module = decode_module = policy = model = bb = head = inner = refs = None
    gc.collect()
    verify(folder, expected_all, enc_inputs, tokens, noise_shape=(1, horizon, adim), steps=denoise_steps,
           buckets=mcfg.num_timestep_buckets, ranges=ranges)

    graphs = {
        "encoder": {"file": "encoder.onnx", "inputs": {n: n for n in enc_inputs},
                    "outputs": {n: n for n in ("vl_embeds", "state_features", "image_mask", "attn_mask")}},
        "denoise": {"file": "denoise.onnx",
                    "inputs": {n: n for n in ("sample", "timestep", "vl_embeds", "state_features", "image_mask", "attn_mask")},
                    "outputs": {"next_sample": "next_sample"}},
        "decode": {"file": "decode.onnx", "inputs": {"sample": "sample"}, "outputs": {"actions": "actions"}},
    }
    identity = {"mean": [0.0] * dim, "std": [1.0] * dim}
    return {
        "schema": 3, "control_hz": ctx["control_hz"], "id": args.id, "version": args.version, "family": "groot",
        "robot_id": args.robot_id, "uses_task": True, "state_dim": dim, "action_dim": dim,
        "chunk_size": horizon, "exec_steps": args.exec_steps, "denoise_steps": denoise_steps, "cameras": cameras,
        "joint_map": {"state": names, "action": names}, "synergies": {},
        "normalization": {"state": identity, "action": identity},
        "joint_limits": ctx["limits"], "joint_velocity_limits": ctx["velocities"], "graphs": graphs,
        "sha256": {file.name: _digest(file) for file in sorted(folder.iterdir()) if file.is_file()},
        **args.eval_provenance,
    }


class _Patched:
    """Temporarily replace Qwen3VLVisionAttention.forward with the fixed-window version."""

    def __init__(self, module, forward):
        self.cls, self.forward = module.Qwen3VLVisionAttention, forward

    def __enter__(self):
        self.original, self.cls.forward = self.cls.forward, self.forward
        return self

    def __exit__(self, *exc):
        self.cls.forward = self.original
        return False

    def __bool__(self):
        return True


def export(module, example, path, input_names, output_names, dynamic_shapes):
    import onnx
    import torch

    torch.onnx.export(module, example, path, input_names=input_names, output_names=output_names, opset_version=18,
                      dynamo=True, external_data=True, dynamic_shapes=dynamic_shapes)
    onnx.checker.check_model(str(path))
    print(f"Exported {path.name}", flush=True)


def verify(folder, expected, enc_inputs, tokens, noise_shape, steps, buckets, ranges):
    """Run the exported graphs with onnxruntime.

    1. Against the same PyTorch model fed the graph's own pixels: must match within RTOL/ATOL (graph correctness).
    2. Against the untouched LeRobot pipeline: within PIPELINE_TOL of each joint's action range. The two differ only by
       the +-1 uint8 level that cv2 rounds differently on part of the resized pixels."""
    import numpy as np
    import onnxruntime as ort
    import torch

    def session(name):
        return ort.InferenceSession(str(folder / f"{name}.onnx"), providers=["CPUExecutionProvider"])

    enc_out = {}
    with torch.no_grad():
        encoder = session("encoder")
        for seed, state, images, task, _, _ in expected:
            feed = {"state": state[None].numpy(), **{n: im[None].numpy() for n, im in zip(enc_inputs[1:-1], images)},
                    "task_ids": tokens(task).numpy()}
            enc_out[seed] = encoder.run(None, feed)
        del encoder
        gc.collect()
        denoise, decode = session("denoise"), session("decode")
        for seed, _, _, _, want, exact in expected:
            ve, sf, im, am = enc_out[seed]
            torch.manual_seed(seed)
            x = torch.randn(*noise_shape).numpy()
            for i in range(steps):
                x, = denoise.run(None, {"sample": x, "timestep": np.array([int(i / steps * buckets)], dtype=np.int64),
                                        "vl_embeds": ve, "state_features": sf, "image_mask": im, "attn_mask": am})
            got, = decode.run(None, {"sample": x})
            if got.shape != want.shape or not np.isfinite(got).all():
                raise ValueError(f"Invalid ONNX action shape {got.shape} (expected {want.shape}) or nonfinite values")
            np.testing.assert_allclose(got, exact, rtol=RTOL, atol=ATOL, equal_nan=False)
            drift = np.abs(got - want) / ranges
            print(f"PyTorch/ONNX sample {seed}: max absolute error {np.max(np.abs(got - exact)):.6g} vs the same model on "
                  f"the graph's pixels; {np.max(np.abs(got - want)):.6g} ({np.max(drift):.2%} of the joint range) vs the "
                  f"untouched LeRobot pipeline", flush=True)
            if np.max(drift) > PIPELINE_TOL:
                raise ValueError(f"Deployed actions differ from the LeRobot pipeline by {np.max(drift):.2%} of the joint range "
                                 f"(limit {PIPELINE_TOL:.0%})")

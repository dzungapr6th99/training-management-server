"""Export a native NVIDIA Isaac-GR00T N1.7 checkpoint (checkpoint-N from the Studio GR00T job) to a robot-agent bundle.

No LeRobot involved: processor, statistics and model come from the checkpoint through NVIDIA's gr00t package. The graphs
have the same names and tensors as export_groot.py, so the Rust runtime loads them unchanged. Stages, each a process:

  reference  (gr00t python, GPU)  Gr00tPolicy as NVIDIA ships it (bf16) on real dataset frames, with stored noise
  encoder    (gr00t python, CPU)  encoder.onnx, decode.onnx, tokenizer.json, groot.json + fp32 stage checks
  denoise    (gr00t python, CPU)  denoise.onnx
  package    (any python with onnxruntime) run the ONNX graphs on the reference frames, compare with Gr00tPolicy, zip

Supports joint state with optional extra state, one absolute action group and one-frame checkpoints with the albumentations image path."""
import argparse
import gc
import hashlib
import json
import os
import re
from pathlib import Path
from zipfile import ZIP_STORED, ZipFile

TAG = "new_embodiment"
MAX_TASK_TOKENS = 256
FEATURES = ["vl_embeds", "state_features", "image_mask", "attn_mask"]
# deployed fp32 vs NVIDIA's bf16 policy, same noise: mean over all joints/steps, as a share of each joint's action range
MEAN_TOL = 0.01


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def formal(text):  # same expression as Gr00tN1d7Processor
    return re.sub(r"[^\w\s]", "", text.lower())


def check_supported(ckpt):
    k = read_json(ckpt / "processor_config.json")["processor_kwargs"]
    m = k["modality_configs"][TAG]
    a = m["action"]
    ok = (k["use_albumentations"] and not k["letter_box_transform"] and not k["use_mean_std"] and k["formalize_language"]
          and not k["apply_sincos_state_encoding"] and not k["exclude_state"] and not k["strict_action_padding_mask"]
          and m["state"]["delta_indices"] == [0] and m["video"]["delta_indices"] == [0]
          and (len(m["state"]["modality_keys"]) == 1 or m["state"]["modality_keys"] == ["joints", "extra"]) and len(a["modality_keys"]) == 1
          and all(str(c["rep"]).upper().endswith("ABSOLUTE") for c in a["action_configs"])
          and not any(m[x].get(y) for x in ("state", "action") for y in ("mean_std_embedding_keys", "sin_cos_embedding_keys")))
    if not ok:
        raise SystemExit("This GR00T checkpoint uses an option the exporter does not reproduce")
    return k, m


def pick_action_space(e, state_names, wanted=""):
    """Action space to export: the one asked for, else the one whose joints equal the training state columns in order
    (e.g. arms + hands + head on the pan-tilt robot), else joint_full (the old default)."""
    if wanted:
        return wanted
    for name in e.spec["action_spaces"]:
        if e.action_space(name) == list(state_names):
            return name
    return "joint_full"


def offline_tokenizer_fix():
    """transformers 4.57.3 asks the Hub for the model's tags even offline; answer locally (the model is not Mistral)."""
    if os.environ.get("HF_HUB_OFFLINE") == "1":
        from types import SimpleNamespace

        import huggingface_hub

        huggingface_hub.model_info = lambda *a, **k: SimpleNamespace(tags=[])


def load_policy(args, device):
    from gr00t.data.embodiment_tags import EmbodimentTag
    from gr00t.policy.gr00t_policy import Gr00tPolicy

    return Gr00tPolicy(EmbodimentTag.NEW_EMBODIMENT, str(args.checkpoint), device=device)


def _pick_reference_samples(dataset_dir: Path):
    """Return 6 (episode_idx, frac) pairs. Uses the canonical 6 indices when available, else spreads across existing episodes."""
    canonical = ((0, 0.0), (20, 0.3), (75, 0.5), (110, 0.7), (150, 0.15), (199, 0.9))
    chunk0 = dataset_dir / "data/chunk-000"
    if all((chunk0 / f"episode_{ep:06d}.parquet").is_file() for ep, _ in canonical):
        return list(canonical)
    ep_files = sorted(dataset_dir.glob("data/chunk-*/episode_*.parquet"))
    if not ep_files:
        raise SystemExit(f"No episode_*.parquet found under {dataset_dir / 'data'}")
    ep_indices = [int(re.search(r"episode_(\d+)\.parquet$", p.name).group(1)) for p in ep_files]
    fracs = (0.0, 0.3, 0.5, 0.7, 0.15, 0.9)
    n_pick = min(6, len(ep_indices))
    picked = [ep_indices[min(len(ep_indices) - 1, round(i * (len(ep_indices) - 1) / max(1, n_pick - 1)))] for i in range(n_pick)]
    return [(ep, fracs[i % len(fracs)]) for i, ep in enumerate(picked)]


def _decode_video_frame(video_path: Path, frame_idx: int):
    """Decode a single RGB uint8 (H, W, 3) frame via torchcodec, falling back to PyAV if torchcodec FFmpeg bindings differ."""
    try:
        from torchcodec.decoders import VideoDecoder

        dec = VideoDecoder(str(video_path), dimension_order="NHWC")
        return dec[frame_idx].numpy()
    except Exception:
        import av
        import numpy as np

        with av.open(str(video_path)) as container:
            for i, frame in enumerate(container.decode(video=0)):
                if i == frame_idx:
                    return np.asarray(frame.to_ndarray(format="rgb24"), dtype=np.uint8)
        raise RuntimeError(f"Could not decode frame {frame_idx} from {video_path}")


def stage_reference(args):
    """Real frames from the prepared dataset -> Gr00tPolicy actions (bf16, flash attention), with the noise we feed it."""
    import numpy as np
    import pandas as pd
    import torch

    _, m = check_supported(args.checkpoint)
    views, skey, akey = m["video"]["modality_keys"], m["state"]["modality_keys"][0], m["action"]["modality_keys"][0]
    lang = m["language"]["modality_keys"][0]
    use_extra = "extra" in m["state"]["modality_keys"]
    modality = read_json(args.dataset / "meta/modality.json")
    tasks = {t["task_index"]: t["task"] for t in map(json.loads, open(args.dataset / "meta/tasks.jsonl", encoding="utf-8"))}
    policy = load_policy(args, "cuda:0")
    horizon = int(policy.model.config.action_horizon)
    out, n = {}, 0
    real_randn = torch.randn
    chunks = int((read_json(args.dataset / "meta/info.json") or {}).get("chunks_size", 1000))
    for ep, frac in _pick_reference_samples(args.dataset):
        ep_chunk = ep // chunks
        df = pd.read_parquet(args.dataset / f"data/chunk-{ep_chunk:03d}/episode_{ep:06d}.parquet")
        max_start = max(0, len(df) - (horizon + 1))
        t = int(frac * max_start)
        state = np.asarray(df["observation.state"][t], np.float32)
        states = {skey: state[None, None]}
        if use_extra:
            extra = np.asarray(df[modality["state"]["extra"]["original_key"]][t], np.float32)
            states["extra"] = extra[None, None]
            out[f"extra{n}"] = extra
        raw_truth = np.stack(df["action"][t:t + horizon].to_list()).astype(np.float32)
        if len(raw_truth) < horizon:
            pad = np.repeat(raw_truth[-1:], horizon - len(raw_truth), axis=0)
            raw_truth = np.concatenate([raw_truth, pad], axis=0)
        truth = raw_truth
        task = tasks[int(df["task_index"][t])]
        frames = []
        for v in views:
            key = modality["video"][v]["original_key"]
            vpath = args.dataset / f"videos/chunk-{ep_chunk:03d}/{key}/episode_{ep:06d}.mp4"
            frames.append(_decode_video_frame(vpath, t))
        noise = np.random.default_rng(n).standard_normal((1, horizon,
                                                          policy.model.config.max_action_dim)).astype(np.float32)
        torch.randn = lambda *a, dtype=None, device=None, **k: torch.from_numpy(noise).to(device=device, dtype=dtype)
        try:
            action, _ = policy.get_action({"video": {v: f[None, None] for v, f in zip(views, frames)},
                                           "state": states, "language": {lang: [[task]]}})
        finally:
            torch.randn = real_randn
        pred = np.asarray(action[akey])[0]
        # the processor returns the trained steps only (len(action delta_indices), e.g. 16 of a 40-step horizon)
        truth = truth[:len(pred)]
        out.update({f"state{n}": state, f"noise{n}": noise, f"native{n}": pred, f"truth{n}": truth, f"task{n}": np.array(task),
                    **{f"img{n}_{i}": f for i, f in enumerate(frames)}})
        print(f"episode {ep} t {t} {task!r}: native policy vs recorded action, mean |error| "
              f"{np.abs(pred - truth).mean():.4f} rad over {len(pred)} steps", flush=True)
        n += 1
    args.work.mkdir(parents=True, exist_ok=True)
    np.savez(args.work / "reference.npz", n=n, n_cam=len(views), **out)


def load_fp32(args):
    import gr00t.model  # noqa: F401
    import torch
    from transformers import AutoConfig, AutoModel

    cfg = AutoConfig.from_pretrained(args.checkpoint)
    cfg.use_flash_attention = False
    model = AutoModel.from_pretrained(args.checkpoint, config=cfg, dtype=torch.float32).eval()
    model.requires_grad_(False)
    model.float()
    # one embodiment only: slice the per-embodiment tables
    emb = int(read_json(args.checkpoint / "embodiment_id.json")[TAG])
    head = model.action_head
    for mod in (head.state_encoder, head.action_encoder, head.action_decoder):
        for lin in (x for x in mod.modules() if type(x).__name__ == "CategorySpecificLinear"):
            lin.W = torch.nn.Parameter(lin.W.data[emb:emb + 1].clone(), requires_grad=False)
            lin.b = torch.nn.Parameter(lin.b.data[emb:emb + 1].clone(), requires_grad=False)
    gc.collect()
    return model, emb


def export(module, example, path, inputs, outputs, dynamic_shapes):
    import torch

    torch.onnx.export(module, example, str(path), input_names=inputs, output_names=outputs, opset_version=18,
                      dynamo=True, external_data=True, dynamic_shapes=dynamic_shapes, optimize=True)
    print(f"Exported {path.name}", flush=True)


def stage_encoder(args):
    import cv2
    import numpy as np
    import torch
    import torch.nn.functional as F
    from transformers import AutoProcessor
    from transformers.models.qwen3_vl import modeling_qwen3_vl as M

    kw, m = check_supported(args.checkpoint)
    ref = np.load(args.work / "reference.npz")
    views, akey, skey = m["video"]["modality_keys"], m["action"]["modality_keys"][0], m["state"]["modality_keys"][0]
    cams = args.cameras.split(",")
    if len(cams) != len(views):
        raise SystemExit(f"--cameras must name {len(views)} cameras for {views}")
    model, emb = load_fp32(args)
    model.action_head.model = None                     # the DiT is exported by the denoise stage
    gc.collect()
    head, qwen = model.action_head, model.backbone.model
    inner, mcfg = qwen.model, model.config
    processor = AutoProcessor.from_pretrained(args.checkpoint)
    processor.eval()
    proc = processor.processor
    tok = proc.tokenizer
    ncam, side = len(cams), int(kw["shortest_image_edge"])
    shapes = [tuple(ref[f"img0_{i}"].shape) for i in range(ncam)]
    if any(len(shape) != 3 or shape[0] != shape[1] or shape[2] != 3 for shape in shapes):
        raise SystemExit("Camera frames must be square RGB for this GR00T image processor")
    state_keys = m["state"]["modality_keys"]
    use_extra = "extra" in state_keys
    sap = processor.state_action_processor.norm_params[TAG]
    s_lo, s_hi = (np.concatenate([np.asarray(sap["state"][key][x], np.float32).ravel() for key in state_keys])
                  for x in ("min", "max"))
    a_lo, a_hi = (np.asarray(sap["action"][akey][x], np.float32).ravel() for x in ("min", "max"))
    dim = len(s_lo)
    valid = len(m["action"]["delta_indices"])  # trained steps of the action horizon
    stats = read_json(args.checkpoint / "statistics.json")[TAG]["state"]
    q = ("q01", "q99") if kw["use_percentiles"] else ("min", "max")
    if not (np.allclose(s_lo, np.concatenate([stats[key][q[0]] for key in state_keys]))
            and np.allclose(s_hi, np.concatenate([stats[key][q[1]] for key in state_keys]))):
        raise SystemExit("Processor statistics differ from statistics.json")

    # ---- prompt = prefix + task tokens + suffix
    def prompt(text):
        blank = [np.zeros((3, side, side), np.uint8)] * ncam
        vc = processor._apply_vlm_processing(np.stack(blank), text)["vlm_content"]
        return proc(text=[vc["text"]], images=vc["images"], return_tensors="pt", padding=True)

    a, b = prompt("alpha"), prompt("beta gamma delta epsilon")
    ia, ib = a["input_ids"][0].tolist(), b["input_ids"][0].tolist()
    p = next(i for i, (x, y) in enumerate(zip(ia, ib)) if x != y)
    s = next(i for i, (x, y) in enumerate(zip(reversed(ia), reversed(ib))) if x != y)
    prefix, suffix = ia[:p], ia[len(ia) - s:] if s else []
    toks = lambda t: tok(formal(t), add_special_tokens=False)["input_ids"]  # noqa: E731
    for text in {formal(str(ref[f"task{i}"])) for i in range(int(ref["n"]))} | {"alpha", "id like the cola please"}:
        if prompt(text)["input_ids"][0].tolist() != prefix + toks(text) + suffix:
            raise SystemExit(f"Prompt is not prefix + task tokens + suffix for {text!r}")
    rope = lambda e: inner.get_rope_index(e["input_ids"], e["image_grid_thw"], None, e["attention_mask"])[0]  # noqa: E731
    prefix_pos = rope(a)[:, :, :p].clone()
    start = int(prefix_pos.max()) + 1
    for e in (a, b):
        n = e["input_ids"].shape[1] - p
        if not torch.equal(torch.cat([prefix_pos, (start + torch.arange(n)).view(1, 1, -1).expand(3, 1, -1)], 2), rope(e)):
            raise SystemExit("Text positions are not a plain continuation of the image positions")
    grid = a["image_grid_thw"]
    ip = proc.image_processor
    patch, merge, tp = ip.patch_size, ip.merge_size, ip.temporal_patch_size
    g = side // patch
    if grid.tolist() != [[1, g, g]] * ncam or len(set(ip.image_mean)) != 1 or len(set(ip.image_std)) != 1:
        raise SystemExit("Unexpected Qwen image grid or normalisation")
    mean, std = float(ip.image_mean[0]), float(ip.image_std[0])
    crop = int(side * kw["crop_fraction"])
    top = (side - crop) // 2
    area = lambda src, dst: torch.from_numpy(cv2.resize(np.eye(src, dtype=np.float32), (src, dst),  # noqa: E731
                                                        interpolation=cv2.INTER_AREA))

    class ImagePrep(torch.nn.Module):
        """camera frame in 0..1 -> Qwen patches: shrink to `side`, centre crop, resize to `side` (cv2 INTER_AREA)."""

        def __init__(self, cam):
            super().__init__()
            self.register_buffer("w", area(crop, side))
            self.register_buffer("wt", area(crop, side).t().contiguous())
            self.resize = cam != side
            if self.resize:
                self.register_buffer("s", area(cam, side))
                self.register_buffer("st", area(cam, side).t().contiguous())

        def forward(self, x):
            # round, not floor: k/255*255 can land just below k in float32 and floor would darken it by a level
            u = torch.round(x.clamp(0, 1) * 255.0)
            if self.resize:
                u = torch.round(self.s @ u @ self.st).clamp(0, 255)
            u = u[:, :, top:top + crop, top:top + crop]
            u = torch.round(self.w @ u @ self.wt).clamp(0, 255)
            n = ((u / 255.0 - mean) / std).expand(tp, -1, -1, -1)
            t = n.reshape(1, tp, 3, g // merge, merge, patch, g // merge, merge, patch)
            return t.permute(0, 3, 6, 4, 7, 2, 1, 5, 8).reshape(g * g, 3 * tp * patch * patch)

    lengths = [g * g] * ncam

    def vision_attention(self, hidden_states, cu_seqlens=None, rotary_pos_emb=None, position_embeddings=None, **_):
        n = hidden_states.shape[0]
        qq, k, v = self.qkv(hidden_states).reshape(n, 3, self.num_heads, -1).permute(1, 0, 2, 3).unbind(0)
        qq, k = M.apply_rotary_pos_emb_vision(qq, k, *position_embeddings)
        qq, k, v = (t.transpose(0, 1).unsqueeze(0) for t in (qq, k, v))
        outs = [F.scaled_dot_product_attention(*z, scale=self.scaling).transpose(1, 2)
                for z in zip(*(torch.split(t, lengths, dim=2) for t in (qq, k, v)))]
        return self.proj(torch.cat(outs, dim=1).reshape(n, -1))

    class Encoder(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("seqlens", torch.arange(ncam + 1) * g * g)
            self.preps = torch.nn.ModuleList([ImagePrep(shape[0]) for shape in shapes])
            self.visual, self.tm = inner.visual, inner.language_model
            self.vlln, self.vlsa, self.senc = head.vlln, head.vl_self_attention, head.state_encoder
            with torch.no_grad():
                self.register_buffer("vpos", self.visual.fast_pos_embed_interpolate(grid).float())
                rot = self.visual.rot_pos_emb(grid)
            rot = rot.reshape(rot.shape[0], -1).float()
            e = torch.cat((rot, rot), -1)
            self.register_buffer("vcos", e.cos())
            self.register_buffer("vsin", e.sin())
            self.register_buffer("prefix", torch.tensor([prefix]))
            self.register_buffer("suffix", torch.tensor([suffix], dtype=torch.long).reshape(1, -1))
            self.register_buffer("ppos", prefix_pos)
            self.register_buffer("lo", torch.from_numpy(s_lo))
            mask = torch.from_numpy(~np.isclose(s_hi, s_lo))
            self.register_buffer("gain", torch.where(mask, 2.0 / torch.from_numpy(np.where(mask, s_hi - s_lo, 1.0)
                                                                                  .astype(np.float32)), 0.0))
            self.register_buffer("off", torch.where(mask, 1.0, 0.0))
            self.register_buffer("emb", torch.zeros(1, dtype=torch.long))

        def backbone(self, pixels, task_ids):
            vis, tm = self.visual, self.tm
            x = vis.patch_embed(pixels) + self.vpos
            deep = []
            for i, blk in enumerate(vis.blocks):
                x = blk(x, cu_seqlens=self.seqlens, position_embeddings=(self.vcos, self.vsin))
                if i in vis.deepstack_visual_indexes:
                    deep.append(vis.deepstack_merger_list[vis.deepstack_visual_indexes.index(i)](x))
            x = vis.merger(x)
            ids = torch.cat([self.prefix, task_ids, self.suffix], 1)
            n = ids.shape[1] - self.prefix.shape[1]
            pos = torch.cat([self.ppos, (start + torch.arange(n)).view(1, 1, -1).expand(3, 1, -1)], 2)
            mask = (ids == qwen.config.image_token_id).unsqueeze(-1)
            idx = (mask[..., 0].long().cumsum(-1) - 1).clamp(min=0)[0]
            h = torch.where(mask, x[idx].unsqueeze(0), tm.embed_tokens(ids))
            pe = tm.rotary_emb(h, pos)
            for i, layer in enumerate(tm.layers):
                h = layer(h, attention_mask=None, position_ids=None, past_key_values=None, position_embeddings=pe)
                if i < len(deep):
                    h = h + torch.where(mask, deep[i][idx].unsqueeze(0), torch.zeros_like(h))
            return h, mask[..., 0]

        def forward(self, state, images, task_ids, extra=None):
            if extra is not None:
                state = torch.cat((state, extra), dim=-1)
            h, mask = self.backbone(torch.cat([pr(i) for pr, i in zip(self.preps, images)], 0), task_ids)
            vl = self.vlsa(self.vlln(h))
            n = (state - self.lo) * self.gain - self.off
            if kw["clip_outliers"]:
                n = n.clamp(-1.0, 1.0)
            n = F.pad(n, (0, mcfg.max_state_dim - dim)).unsqueeze(1)
            return vl, self.senc(n, self.emb), mask, torch.ones_like(mask)

    class Decode(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("lo", torch.from_numpy(a_lo))
            self.register_buffer("hi", torch.from_numpy(a_hi))

        def forward(self, sample):
            y = sample[..., :len(a_lo)].clamp(-1.0, 1.0)
            if valid < sample.shape[1]:  # rows past the trained steps are untrained: hold the last trained one
                y = torch.cat([y[:, :valid], y[:, valid - 1:valid].expand(-1, sample.shape[1] - valid, -1)], 1)
            return (y + 1.0) * 0.5 * (self.hi - self.lo) + self.lo

    # ---- stage checks on real frames against NVIDIA's processor and (fp32) backbone
    from gr00t.data.embodiment_tags import EmbodimentTag
    from gr00t.data.types import MessageType, VLAStepData

    enc = Encoder().eval()
    check_indices = sorted({0, min(3, int(ref["n"]) - 1)})
    with torch.no_grad():
        for i in check_indices:
            frames = [ref[f"img{i}_{c}"] for c in range(ncam)]
            states = {skey: ref[f"state{i}"][None]}
            if use_extra:
                states["extra"] = ref[f"extra{i}"][None]
            step = VLAStepData(images={v: f[None] for v, f in zip(views, frames)}, states=states,
                               actions={}, text=str(ref[f"task{i}"]), embodiment=EmbodimentTag.NEW_EMBODIMENT)
            batch = processor.collator([processor([{"type": MessageType.EPISODE_STEP.value, "content": step}])])["inputs"]
            x = [torch.from_numpy(f).permute(2, 0, 1)[None].float() / 255.0 for f in frames]
            pix = torch.cat([pr(y) for pr, y in zip(enc.preps, x)], 0)
            d = (pix - batch["pixel_values"]).abs()
            level = 1.0 / (255.0 * std)
            print(f"frame {i}: pixel diff max {float(d.max()) / level:.2f} levels, {float((d > level / 2).float().mean()):.1%} differ",
                  flush=True)
            if float(d.max()) > 2.01 * level or float((d > 1.01 * level).float().mean()) > 0.01:
                raise SystemExit("In-graph image preprocessing does not reproduce the NVIDIA processor")
            tids = torch.tensor([toks(str(ref[f"task{i}"]))])
            if batch["input_ids"][0].tolist() != prefix + tids[0].tolist() + suffix:
                raise SystemExit("Task tokenisation does not reproduce the NVIDIA prompt")
            joined = np.concatenate(list(states.values()), axis=-1).ravel()
            st = (torch.from_numpy(joined) - enc.lo) * enc.gain - enc.off
            st = st.clamp(-1, 1) if kw["clip_outliers"] else st
            got = batch["state"].float().reshape(-1)
            if float((got[:dim] - st).abs().max()) > 1e-4 or torch.count_nonzero(got[dim:]).item():
                raise SystemExit("State normalisation does not reproduce the NVIDIA processor")
            # the same four inputs Qwen3Backbone.forward passes, without its lm_head
            want = inner(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"],
                         pixel_values=batch["pixel_values"].float(), image_grid_thw=batch["image_grid_thw"],
                         output_hidden_states=True).hidden_states[-1]
            # What Gr00tN1d7 feeds its action head: hidden_states[-1] of the full ConditionalGeneration call (the last
            # layer BEFORE the final norm; calling the inner Qwen3VLModel directly returns the normed one instead)
            want = qwen(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"],
                        pixel_values=batch["pixel_values"].float(), image_grid_thw=batch["image_grid_thw"],
                        output_hidden_states=True).hidden_states[-1]
            h, _ = enc.backbone(batch["pixel_values"].float(), tids)
            err = float((h - want).abs().mean() / want.abs().mean())
            print(f"frame {i}: backbone relative error {err:.2e}", flush=True)
            if err > 1e-3:
                raise SystemExit("The hand-built backbone does not reproduce the NVIDIA one")

    qwen.lm_head = None

    M.Qwen3VLVisionAttention.forward = vision_attention
    args.work.mkdir(parents=True, exist_ok=True)
    out = args.work / "bundle"
    out.mkdir(exist_ok=True)
    names = [f"image_{c}" for c in cams]
    example = (torch.from_numpy(ref["state0"])[None],
               [torch.from_numpy(ref[f"img0_{c}"]).permute(2, 0, 1)[None].float() / 255.0 for c in range(ncam)],
               torch.tensor([toks(str(ref["task0"]))]))
    extra_names = ["extra"] if use_extra else []
    dynamic = {"state": None, "images": [None] * ncam, "task_ids": {1: torch.export.Dim("task_tokens", min=1, max=MAX_TASK_TOKENS)}}
    if use_extra:
        example = (*example, torch.from_numpy(ref["extra0"])[None])
        dynamic["extra"] = None
    with torch.no_grad():
        vl, sf, im, am = enc(*example)
        torch.save((vl, sf, im, am), args.work / "features.pt")
        export(Decode().eval(), (torch.zeros(1, mcfg.action_horizon, mcfg.max_action_dim),), out / "decode.onnx",
               ["sample"], ["actions"], None)
        export(enc, example, out / "encoder.onnx", ["state", *names, "task_ids", *extra_names], FEATURES, dynamic)
    tok.backend_tokenizer.save(str(out / "tokenizer.json"))
    steps = int(mcfg.num_inference_timesteps)
    (out / "groot.json").write_text(json.dumps({
        "formalize_language": True, "max_task_tokens": MAX_TASK_TOKENS, "prefix_ids": prefix, "suffix_ids": suffix,
        "image_token_id": int(qwen.config.image_token_id), "noise_shape": [1, mcfg.action_horizon, mcfg.max_action_dim],
        "denoise_steps": steps, "timesteps": [int(i / steps * mcfg.num_timestep_buckets) for i in range(steps)],
        "state_pad_dim": mcfg.max_state_dim, "camera_order": cams, "embodiment_tag": TAG, "embodiment_id": emb,
        "grid": [1, g, g], "crop": [crop, top]}, indent=2) + "\n", encoding="utf-8")
    (args.work / "meta.json").write_text(json.dumps({
        "cams": cams, "shapes": shapes, "state_dim": len(ref["state0"]), "use_extra": use_extra, "action_dim": len(a_lo), "chunk": int(mcfg.action_horizon), "valid_steps": valid,
        "a_lo": a_lo.tolist(), "a_hi": a_hi.tolist(), "training_steps": checkpoint_steps(args.checkpoint)}), encoding="utf-8")


def make_denoise(model):
    import torch

    head, cfg = model.action_head, model.config
    steps = int(cfg.num_inference_timesteps)

    class Denoise(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.aenc, self.dit, self.adec = head.action_encoder, head.model, head.action_decoder
            self.pos = head.position_embedding if cfg.add_pos_embed else None
            self.register_buffer("emb", torch.zeros(1, dtype=torch.long))

        def forward(self, sample, timestep, vl_embeds, state_features, image_mask, attn_mask):
            f = self.aenc(sample, timestep, self.emb)
            if self.pos is not None:
                f = f + self.pos(torch.arange(f.shape[1])).unsqueeze(0)
            o = self.dit(hidden_states=torch.cat((state_features, f), 1), encoder_hidden_states=vl_embeds, timestep=timestep,
                         image_mask=image_mask, backbone_attention_mask=attn_mask)
            return sample + (1.0 / steps) * self.adec(o, self.emb)[:, -cfg.action_horizon:]

    return Denoise().eval(), cfg


def stage_denoise(args):
    import torch

    model, _ = load_fp32(args)
    model.backbone = None
    gc.collect()
    module, cfg = make_denoise(model)
    seq = torch.export.Dim("seq", min=8, max=1024)
    ex = (torch.randn(1, cfg.action_horizon, cfg.max_action_dim), torch.tensor([0]), *torch.load(args.work / "features.pt"))
    with torch.no_grad():
        export(module, ex, args.work / "bundle" / "denoise.onnx", ["sample", "timestep", *FEATURES], ["next_sample"],
               {"sample": None, "timestep": None, "vl_embeds": {1: seq}, "state_features": None, "image_mask": {1: seq},
                "attn_mask": {1: seq}})


def checkpoint_steps(checkpoint):
    if checkpoint is None:
        return None
    state = checkpoint / "trainer_state.json"
    if state.is_file():
        step = read_json(state).get("global_step")
        if type(step) is int and step >= 0:
            return step
    match = re.fullmatch(r"checkpoint-([0-9]+)", checkpoint.resolve().name)
    return int(match[1]) if match else None


def manifest_inputs(meta: dict, namespace: str, dataset: Path, checkpoint: Path) -> dict:
    fields = {"cameras": [
        {"key": key, "topic": f"/{namespace}/{key}/image_raw", "width": shape[1], "height": shape[0]}
        for key, shape in zip(meta["cams"], meta["shapes"], strict=True)
    ]}
    selection = dataset / "meta/studio_inputs.json"
    lineage = checkpoint / "studio_inputs.json"
    if not lineage.is_file():
        lineage = checkpoint.parent.parent / f"{checkpoint.parent.name}.studio_inputs.json"
    if selection.is_file():
        fields["vector_inputs"] = read_json(selection)["vector_inputs"]
    if lineage.is_file():
        fields["sources"] = read_json(lineage)["sources"]
    return fields


def stage_package(args):
    import sys

    import numpy as np
    import onnxruntime as ort
    from tokenizers import Tokenizer

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from embodiment import Embodiment

    meta, b = read_json(args.work / "meta.json"), args.work / "bundle"
    steps = meta.get("training_steps")
    package_steps = checkpoint_steps(args.checkpoint)
    if steps is not None and package_steps is not None and steps != package_steps:
        raise SystemExit("Package checkpoint does not match the exported checkpoint's training step")
    if steps is None:
        steps = package_steps
    rt = read_json(b / "groot.json")
    if args.exec_steps > meta.get("valid_steps", meta["chunk"]):
        raise SystemExit(f"--exec-steps {args.exec_steps} exceeds the {meta.get('valid_steps')} trained action steps")
    e = Embodiment(args.embodiment)
    info = read_json(args.dataset / "meta/info.json")["features"]
    names = e.action_space(pick_action_space(e, info["observation.state"]["names"], args.action_space))
    if len(names) != meta["state_dim"] or len(names) != meta["action_dim"]:
        raise SystemExit("Checkpoint dimensions do not match the embodiment")
    if info["observation.state"]["names"] != names or [x.removesuffix("_target") for x in info["action"]["names"]] != names:
        raise SystemExit("Training joint order differs from the embodiment")
    ref, tok = np.load(args.work / "reference.npz"), Tokenizer.from_file(str(b / "tokenizer.json"))
    span = np.maximum(np.array(meta["a_hi"]) - np.array(meta["a_lo"]), 1e-3)
    n, feats = int(ref["n"]), []
    # graph optimisation off: constant folding over a 7 GB graph would double its memory
    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
    run = lambda f: ort.InferenceSession(str(b / f), so, providers=["CPUExecutionProvider"])  # noqa: E731
    enc = run("encoder.onnx")
    for i in range(n):
        ids = tok.encode(formal(str(ref[f"task{i}"])), add_special_tokens=False).ids
        extras = {"extra": ref[f"extra{i}"][None]} if meta["use_extra"] else {}
        feats.append(enc.run(None, {"state": ref[f"state{i}"][None], "task_ids": np.array([ids], np.int64), **extras, **{
            f"image_{c}": ref[f"img{i}_{k}"].transpose(2, 0, 1)[None].astype(np.float32) / 255.0
            for k, c in enumerate(meta["cams"])}}))
    del enc
    gc.collect()
    den, dec = run("denoise.onnx"), run("decode.onnx")
    report = []
    for i in range(n):
        x = ref[f"noise{i}"]
        for t in rt["timesteps"]:
            x, = den.run(None, {"sample": x, "timestep": np.array([t], np.int64), **dict(zip(FEATURES, feats[i]))})
        got = dec.run(None, {"sample": x})[0][0][:len(ref[f"native{i}"])]
        rel = np.abs(got - ref[f"native{i}"]) / span
        report.append(float(rel.mean()))
        print(f"frame {i} {str(ref[f'task{i}'])!r}: ONNX vs Gr00tPolicy mean {rel.mean():.3%} max {rel.max():.2%} of the joint "
              f"range; error vs recorded action ONNX {np.abs(got - ref[f'truth{i}']).mean():.4f}, "
              f"Gr00tPolicy {np.abs(ref[f'native{i}'] - ref[f'truth{i}']).mean():.4f} rad", flush=True)
    if not np.isfinite(report).all() or max(report) > MEAN_TOL:
        raise SystemExit(f"ONNX differs from Gr00tPolicy by {max(report):.2%} (limit {MEAN_TOL:.0%})")
    digest = lambda p: hashlib.file_digest(p.open("rb"), "sha256").hexdigest()  # noqa: E731
    scale = e.spec.get("limits", {}).get("vel_scale", 1.0)
    io = lambda f, i, o: {"file": f, "inputs": {x: x for x in i}, "outputs": {x: x for x in o}}  # noqa: E731
    one = {"mean": [0.0] * len(names), "std": [1.0] * len(names)}     # normalisation is inside the graphs
    manifest = {
        "schema": 3, "control_hz": e.spec["control_hz"], "id": args.id, "version": args.version, "family": "groot",
        "robot_id": args.robot_id, "uses_task": True, "state_dim": len(names), "action_dim": len(names),
        "chunk_size": meta["chunk"], "exec_steps": args.exec_steps, "denoise_steps": rt["denoise_steps"],
        **manifest_inputs(meta, args.sim_namespace, args.dataset, args.checkpoint),
        "joint_map": {"state": names, "action": names}, "synergies": {}, "normalization": {"state": one, "action": one},
        "joint_limits": {j: [e.limits[j]["lower"], e.limits[j]["upper"]] for j in names},
        "joint_velocity_limits": {j: e.limits[j]["velocity"] * scale for j in names},
        "graphs": {"encoder": io("encoder.onnx", ["state", *(f"image_{c}" for c in meta["cams"]), "task_ids",
                                                   *(["extra"] if meta["use_extra"] else [])], FEATURES),
                   "denoise": io("denoise.onnx", ["sample", "timestep", *FEATURES], ["next_sample"]),
                   "decode": io("decode.onnx", ["sample"], ["actions"])},
        "sha256": {f.name: digest(f) for f in sorted(b.iterdir()) if f.is_file() and f.name != "manifest.json"},
    }
    if steps is not None:
        manifest["training_steps"] = steps
    (b / "manifest.json").write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    if args.out.exists():
        raise SystemExit(f"Destination already exists: {args.out}")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    part = args.out.with_suffix(".part")
    with ZipFile(part, "w", compression=ZIP_STORED) as z:
        for f in sorted(b.iterdir()):
            z.write(f, f.name)
    os.rename(part, args.out)
    print(f"Exported {args.robot_id}/{args.id}/{args.version} to {args.out}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=("reference", "encoder", "denoise", "package"))
    ap.add_argument("--checkpoint", type=Path, help="native checkpoint-N folder")
    ap.add_argument("--dataset", type=Path, help="prepared native dataset the checkpoint was trained on")
    ap.add_argument("--work", type=Path, required=True, help="working folder shared by the stages")
    ap.add_argument("--cameras", default="camera1", help="robot camera names, in the checkpoint's video key order")
    ap.add_argument("--embodiment", type=Path)
    ap.add_argument("--action-space", default="", help="package: embodiment action space (default: match the dataset columns)")
    ap.add_argument("--robot-id", default="yellowarm_orca_dual")
    ap.add_argument("--sim-namespace", default="yellowarm_sim")
    ap.add_argument("--id", default="groot-shop-head")
    ap.add_argument("--version", default="v1")
    ap.add_argument("--exec-steps", type=int, default=16)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    if a.stage != "package":
        offline_tokenizer_fix()
    {"reference": stage_reference, "encoder": stage_encoder, "denoise": stage_denoise, "package": stage_package}[a.stage](a)

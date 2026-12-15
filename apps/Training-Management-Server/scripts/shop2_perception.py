"""Item positions from the head camera: LocateAnything (text -> boxes) -> MobileSAM (box -> mask) -> Astra depth
(mask -> 3D points) -> robot root frame. Runs offline on shop2_sim.py --depth-memory --scene-labels episodes.

The real robot can compute the same thing (head RGB + depth + pan/tilt FK), so these columns are robot-side
inputs; the sim ground truth (obj_pose_robot) is used only to score them (--eval).

Run with E:\\AI-20K\\envs\\perception\\Scripts\\python.exe (transformers 4.57.1 for LocateAnything's remote code).

  --eval EPISODE.npz --frames 120,231,400   score detections against the ground truth, save overlays
  --pack RAW --out PACK --every 50          (CPU) copy every N-th frame's RGB, depth and head pose of each episode
                                            into PACK/<item>/episode_XXXX.frames.npz (small: send these to the GPU box)
  --batch PACK                              (GPU) write episode_XXXX.perception.npz next to each frames.npz; resumable
Then copy the *.perception.npz files next to the raw episodes; npz_to_lerobot.py --extras perception reads them.

Batch mode asks for every item type in PHRASES (one query each: the sim's item list is not known on the robot) and
merges boxes that overlap across phrases into one object whose type bits are all the phrases that claimed it:
LocateAnything finds the items well but labels a coffee can "coca cola can" too, so a type bit means "may be".
"""

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

LA_REPO = "nvidia/LocateAnything-3B"
LA_REV = "c32291ca5e996f5a7a485845b4f57a233936bba0"
NANOSAM_ROOT = Path(os.environ.get("NANOSAM_ROOT", "E:/AI-20K/models/nanosam"))
MOBILE_SAM = NANOSAM_ROOT / "data" / "mobile_sam.pt"
NANOSAM_ENCODER = NANOSAM_ROOT / "data" / "resnet18_image_encoder.engine"
NANOSAM_DECODER = NANOSAM_ROOT / "data" / "mobile_sam_mask_decoder.engine"
# item type -> phrase asked to LocateAnything (what the item looks like, not the sim key)
PHRASES = {
    "coca_cola": "coca cola can", "pepsi": "pepsi can", "lime_soda": "lime soda can", "snack_box": "snack box",
    "milk_carton": "milk carton", "water_bottle": "water bottle", "brown_coffee": "coffee can",
    "yakult": "yakult bottle",
}
TYPE_NAMES = list(PHRASES)
SLOTS = 16  # objects kept per frame (nearest first)
MERGE_IOU = 0.6
SAM_NAMES = {"nanosam": "NVIDIA NanoSAM (resnet18 encoder, TensorRT fp16)", "mobilesam": "MobileSAM"}


def generator(sam):
    return f"{LA_REPO}@{LA_REV[:8]} (one query per phrase) + {SAM_NAMES[sam]} + head depth (shop2_perception.py)"


class Locator:
    def __init__(self, gpu_gb):
        from transformers import AutoModel, AutoProcessor, AutoTokenizer

        path = snapshot_path()
        self.tok = AutoTokenizer.from_pretrained(path, trust_remote_code=True)
        self.proc = AutoProcessor.from_pretrained(path, trust_remote_code=True)
        kw = dict(torch_dtype=torch.bfloat16, trust_remote_code=True)
        if gpu_gb > 0:  # share the GPU with the running sims: spill the rest to CPU RAM
            kw.update(device_map="auto", max_memory={0: f"{gpu_gb}GiB", "cpu": "48GiB"})
            self.model = AutoModel.from_pretrained(path, **kw).eval()
        else:
            self.model = AutoModel.from_pretrained(path, **kw).to("cuda").eval()

    @torch.no_grad()
    def detect(self, img, phrases, mode="hybrid"):
        prompt = "Locate all the instances that matches the following description: " + "</c>".join(phrases) + "."
        msgs = [{"role": "user", "content": [{"type": "image", "image": img}, {"type": "text", "text": prompt}]}]
        text = self.proc.py_apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        images, videos = self.proc.process_vision_info(msgs)
        inp = self.proc(text=[text], images=images, videos=videos, return_tensors="pt").to("cuda")
        out = self.model.generate(pixel_values=inp["pixel_values"].to(torch.bfloat16), input_ids=inp["input_ids"],
                                  attention_mask=inp["attention_mask"], image_grid_hws=inp.get("image_grid_hws"),
                                  tokenizer=self.tok, max_new_tokens=1024, use_cache=True, generation_mode=mode,
                                  temperature=0.0 + 1e-5, do_sample=False, top_p=0.9, repetition_penalty=1.1,
                                  verbose=False)
        return out[0] if isinstance(out, tuple) else out


def snapshot_path():
    from huggingface_hub import snapshot_download

    return snapshot_download(LA_REPO, revision=LA_REV, local_files_only=True)


def parse(answer, phrases, w, h):
    """[(phrase, (x1, y1, x2, y2) px)]: each box takes the last phrase named before it in the answer."""
    out, label = [], (phrases[0] if len(phrases) == 1 else None)
    for m in re.finditer(r"<box><(\d+)><(\d+)><(\d+)><(\d+)></box>|([A-Za-z][A-Za-z ]+)", answer):
        if m.group(5):
            name = m.group(5).strip().lower()
            hit = [p for p in phrases if p in name or name in p]
            if hit:
                label = max(hit, key=len)
            continue
        if label:
            x1, y1, x2, y2 = (int(g) for g in m.groups()[:4])
            out.append((label, (x1 / 1000 * w, y1 / 1000 * h, x2 / 1000 * w, y2 / 1000 * h)))
    return out


class Segmenter:
    """Box -> mask. nanosam: NVIDIA NanoSAM (ResNet18 image encoder distilled from MobileSAM + MobileSAM mask decoder,
    TensorRT engines; what the robot would run). mobilesam: MobileSAM in PyTorch (NanoSAM's teacher)."""

    def __init__(self, backend="nanosam"):
        sys.path.insert(0, str(NANOSAM_ROOT / "repo"))
        self.backend = backend
        if backend == "nanosam":
            from nanosam.utils.predictor import Predictor

            self.pred = Predictor(str(NANOSAM_ENCODER), str(NANOSAM_DECODER))
        else:
            from nanosam.mobile_sam import SamPredictor, sam_model_registry

            sam = sam_model_registry["vit_t"](checkpoint=None)
            sam.load_state_dict(torch.load(MOBILE_SAM, map_location="cpu", weights_only=True))
            self.pred = SamPredictor(sam.to("cuda").eval())

    def masks(self, img, boxes):
        if not boxes:
            return []
        out = []
        if self.backend == "nanosam":
            self.pred.set_image(img)
            for b in boxes:  # SAM box prompt = two corner points with labels 2 (top-left) and 3 (bottom-right)
                pts = np.array([[b[0], b[1]], [b[2], b[3]]], np.float32)
                m, iou, _ = self.pred.predict(pts, np.array([2, 3]))
                k = int(torch.as_tensor(iou).reshape(-1).argmax())
                out.append((m[0, k] > 0).detach().cpu().numpy())
            return out
        self.pred.set_image(np.asarray(img))
        for b in boxes:
            m, s, _ = self.pred.predict(box=np.asarray(b, np.float32), multimask_output=False)
            out.append(m[0])
        return out


def lift(mask, depth_mm, K, cam_to_robot):
    """Robot-frame (centre x, y, z of the visible surface, top z, width across the view, n points) of a mask."""
    fx, fy, cx, cy = K
    v, u = np.nonzero(mask & (depth_mm > 0))
    if len(u) < 20:
        return None
    d = depth_mm[v, u].astype(np.float64) / 1000.0
    near = d < np.percentile(d, 80)  # drop mask pixels that leak onto the counter / wall behind
    u, v, d = u[near], v[near], d[near]
    cam = np.stack([(u + 0.5 - cx) / fx * d, -(v + 0.5 - cy) / fy * d, -d], 1)
    p = cam @ cam_to_robot[:3, :3].T + cam_to_robot[:3, 3]
    c = np.median(p, 0)
    return np.r_[c, np.percentile(p[:, 2], 95), np.ptp(p[:, 0]), len(p)]


def run_frame(loc, seg, rgb, depth_mm, K, cam_to_robot, keys, per_phrase=False):
    img = Image.fromarray(rgb)
    if depth_mm.shape != rgb.shape[:2]:  # strided depth (SHOP2_DEPTH_STRIDE): nearest up to the RGB size
        h, w = rgb.shape[:2]
        s = depth_mm.shape[0] / h
        depth_mm = depth_mm[np.arange(h) * depth_mm.shape[0] // h][:, np.arange(w) * depth_mm.shape[1] // w]
        K = [K[0] * (1 / s), K[1] * (1 / s), (K[2] - 0.5) / s + 0.5, (K[3] - 0.5) / s + 0.5]
    phrases = [PHRASES[k] for k in keys]
    t0 = time.time()
    if per_phrase:  # one query per item type: slower, but labels do not bleed between phrases
        answers = [loc.detect(img, [ph]) for ph in phrases]
        dets = [d for ph, a in zip(phrases, answers) for d in parse(a, [ph], *img.size)]
        ans = " | ".join(answers)
    else:
        ans = loc.detect(img, phrases)
        dets = parse(ans, phrases, *img.size)
    t1 = time.time()
    ms = seg.masks(img, [b for _, b in dets])
    t2 = time.time()
    rows = []
    for (ph, b), m in zip(dets, ms):
        key = next(k for k in keys if PHRASES[k] == ph)
        rows.append({"type": key, "box": [round(float(x), 1) for x in b], "mask": m,
                     "xyz": lift(m, depth_mm, K, cam_to_robot)})
    return rows, ans, (t1 - t0, t2 - t1)


def iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def merge(rows):
    """Detections -> objects: boxes overlapping by MERGE_IOU become one object with the union of their type bits."""
    objs = []
    for r in rows:
        if r["xyz"] is None:
            continue
        o = next((o for o in objs if iou(o["box"], r["box"]) >= MERGE_IOU), None)
        if o is None:
            objs.append({"box": r["box"], "xyz": r["xyz"], "types": {r["type"]}})
        else:
            o["types"].add(r["type"])
    objs.sort(key=lambda o: float(np.hypot(o["xyz"][0], o["xyz"][1])))  # nearest to the robot first
    return objs[:SLOTS]


def pack(args):
    """Every N-th frame (and the last) of each episode: what batch mode needs, nothing else."""
    raw, out = Path(args.pack), Path(args.out)
    files = sorted(raw.glob("*/episode_*.npz")) or sorted(raw.glob("episode_*.npz"))
    files = [f for f in files if f.name.count(".") == 1]  # not the *.perception.npz sidecars
    for f in files:
        dst = out / f.relative_to(raw).with_suffix(".frames.npz")
        if dst.exists():
            continue
        with np.load(f) as z:
            n = len(z["camera1"])
            # frame 0 is rendered before the head camera is in place, and the next few have no depth yet
            dm = z["depth_mm"]
            t0 = next(i for i in range(1, n) if (dm[i] > 0).mean() > 0.01)
            t = np.unique(np.r_[np.arange(t0, n, args.every), n - 1])
            arrs = {"t": t, "n_frames": n, "fps": z["fps"], "camera1": z["camera1"][t], "depth_mm": z["depth_mm"][t],
                    "depth_intrinsics": z["depth_intrinsics"], "head_camera_to_robot": z["head_camera_to_robot"][t]}
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.with_name("tmp_" + dst.name)
        np.savez_compressed(tmp, **arrs)
        tmp.replace(dst)
        print(f"[pack] {dst.relative_to(out)}: {len(t)} of {n} frames", flush=True)


def batch(args):
    files = sorted(Path(args.batch).rglob("episode_*.frames.npz"))
    todo = [f for f in files if not f.with_name(f.name.replace(".frames.", ".perception.")).exists()]
    print(f"[batch] {len(files)} episodes, {len(todo)} to do", flush=True)
    if not todo:
        return
    loc, seg = Locator(args.gpu_gb), Segmenter(args.sam)
    for i, f in enumerate(todo):
        t0 = time.time()
        z = np.load(f)
        S = len(z["t"])
        xyz = np.zeros((S, SLOTS, 3), np.float32)
        top = np.zeros((S, SLOTS), np.float32)
        width = np.zeros((S, SLOTS), np.float32)
        valid = np.zeros((S, SLOTS), np.float32)
        types = np.zeros((S, SLOTS, len(TYPE_NAMES)), np.float32)
        box = np.full((S, SLOTS, 4), -1.0, np.float32)
        for j in range(S):
            rows, _, _ = run_frame(loc, seg, z["camera1"][j], z["depth_mm"][j], z["depth_intrinsics"],
                                   z["head_camera_to_robot"][j], TYPE_NAMES, per_phrase=True)
            for k, o in enumerate(merge(rows)):
                xyz[j, k], top[j, k], width[j, k], valid[j, k] = o["xyz"][:3], o["xyz"][3], o["xyz"][4], 1.0
                types[j, k, [TYPE_NAMES.index(t) for t in o["types"]]] = 1.0
                box[j, k] = o["box"]
        dst = f.with_name(f.name.replace(".frames.", ".perception."))
        tmp = dst.with_name("tmp_" + dst.name)
        np.savez_compressed(tmp, t=z["t"], n_frames=z["n_frames"], xyz=xyz, top_z=top, width=width, valid=valid,
                            types=types, box=box, type_names=np.array(TYPE_NAMES), generator=generator(args.sam),
                            image_size=np.array(z["camera1"].shape[1:3]))
        tmp.replace(dst)
        dt = time.time() - t0
        print(f"[batch] {i + 1}/{len(todo)} {f.name}: {S} frames, {int(valid.sum(1).mean())} objects/frame, "
              f"{dt:.0f} s ({dt / S:.1f} s/frame)", flush=True)


def evaluate(args):
    z = np.load(args.eval)
    keys = sorted(set(str(t) for t in z["obj_types"]))
    loc, seg = Locator(args.gpu_gb), Segmenter(args.sam)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    errs, report = [], []
    for t in [int(s) for s in args.frames.split(",")]:
        rows, ans, (t_la, t_sam) = run_frame(loc, seg, z["camera1"][t], z["depth_mm"][t], z["depth_intrinsics"],
                                             z["head_camera_to_robot"][t], keys, args.per_phrase)
        gt_pose, gt_box = z["obj_pose_robot"][t], z["obj_bbox_head"][t]
        visible = [n for n in range(len(gt_box)) if gt_box[n, 0] >= 0]
        matched = []
        for r in rows:
            if r["xyz"] is None:
                continue
            same = [n for n in visible if str(z["obj_types"][n]) == r["type"]]
            if not same:
                matched.append((r["type"], None))
                continue
            n = min(same, key=lambda n: np.linalg.norm(gt_pose[n, :2] - r["xyz"][:2]))
            e = float(np.linalg.norm(gt_pose[n, :2] - r["xyz"][:2]))
            errs.append(e)
            matched.append((r["type"], round(100 * e, 1)))
        report.append({"frame": t, "gt_visible": len(visible), "detected": len(rows),
                       "la_s": round(t_la, 1), "sam_s": round(t_sam, 2), "xy_err_cm": matched, "raw": ans[:400]})
        print(json.dumps(report[-1], ensure_ascii=False), flush=True)
        # overlay: GT boxes green, detections red + mask tint
        im = z["camera1"][t].copy()
        for r in rows:
            im[r["mask"]] = (0.5 * im[r["mask"]] + [100, 0, 0]).astype(np.uint8)
        for boxes, col in ((gt_box[visible], (0, 255, 0)), ([r["box"] for r in rows], (255, 0, 0))):
            for b in boxes:
                u0, v0, u1, v1 = (int(np.clip(x, 0, 719)) for x in b)
                im[v0, u0:u1] = col
                im[v1, u0:u1] = col
                im[v0:v1, u0] = col
                im[v0:v1, u1] = col
        Image.fromarray(im).save(out / f"overlay_t{t}.png")
    summary = {"frames": len(report), "matched": len(errs),
               "xy_err_cm_median": round(100 * float(np.median(errs)), 1) if errs else None,
               "xy_err_cm_p90": round(100 * float(np.percentile(errs, 90)), 1) if errs else None}
    print(json.dumps(summary), flush=True)
    (out / "eval.json").write_text(json.dumps({"summary": summary, "frames": report}, indent=1, ensure_ascii=False),
                                   encoding="utf-8")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--eval", help="episode npz recorded with --depth-memory --scene-labels")
    mode.add_argument("--pack", help="raw dataset dir (<item>/episode_*.npz)")
    mode.add_argument("--batch", help="dir of *.frames.npz written by --pack")
    ap.add_argument("--every", type=int, default=50, help="--pack: keep every N-th frame (25 fps raw: 50 = 0.5 Hz)")
    ap.add_argument("--frames", default="100,231,400")
    ap.add_argument("--out", default="E:/AI-20K/scratch/perception_eval", help="--eval: report dir; --pack: pack dir")
    ap.add_argument("--sam", choices=list(SAM_NAMES), default="nanosam", help="box -> mask model")
    ap.add_argument("--per-phrase", action="store_true", help="one LocateAnything query per item type")
    ap.add_argument("--gpu-gb", type=float, default=0, help="GPU memory cap for LocateAnything (0 = all on GPU)")
    args = ap.parse_args()
    pack(args) if args.pack else batch(args) if args.batch else evaluate(args)


if __name__ == "__main__":
    main()

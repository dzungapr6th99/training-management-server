"""Make or check an eval package (grasp-eval/1): per-case results, failure analysis, a video of every failure. Needs PyAV.

    python eval_package.py pack --results run.jsonl --captures run.captures --script shop2_sim.py --name my-eval \
        --profile groot-shop2-reach --version v3 --out my-eval.zip          upload the zip on the web, "Quản lý eval"
    python eval_package.py check my-eval.zip                                the same check as the server's

`--install <data-root>` puts the package straight into this machine's eval store instead of a zip (the web's jobs).
The rules live in src/services/eval_package.py; results rows as written by shop2_sim.py --capture, or by any script that
records with eval_capture.py.
"""

import argparse
import json
import shutil
import sys
import tempfile
import zipfile
from fractions import Fraction
from pathlib import Path
from mhh_paths import ROOT as STUDIO_ROOT

ROOT = STUDIO_ROOT
sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_capture import DEFAULT_CRITERIA, needs_video, row_case, safe_name  # noqa: E402

sys.path.insert(0, str(ROOT))
from src.services import eval_package as rules  # noqa: E402


def encode(folder, out):
    """The frames of one case -> H.264 mp4 in simulated time."""
    import av
    import numpy as np
    from PIL import Image

    info = json.loads((folder / "info.json").read_text(encoding="utf-8"))
    frames = sorted(folder.glob("*.jpg"))
    if len(frames) != info["frames"] or not frames:
        raise SystemExit(f"{folder}: {len(frames)} frames, info.json says {info['frames']}")
    tmp = out.with_suffix(".part.mp4")
    with av.open(str(tmp), "w", options={"movflags": "faststart"}) as c:
        s = c.add_stream("libx264", rate=Fraction(info["hz"]).limit_denominator(1000) / info["every"])
        s.options = {"crf": "23", "preset": "veryfast"}
        s.pix_fmt = "yuv420p"
        for n, f in enumerate(frames):
            img = np.asarray(Image.open(f).convert("RGB"))
            img = img[: img.shape[0] // 2 * 2, : img.shape[1] // 2 * 2]
            if n == 0:
                s.height, s.width = img.shape[:2]
            for pkt in s.encode(av.VideoFrame.from_ndarray(img, format="rgb24")):
                c.mux(pkt)
        for pkt in s.encode():
            c.mux(pkt)
    tmp.replace(out)


def last_rows(results):
    rows = {}
    for line in results.read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            r["case"] = row_case(r)
            rows[r["case"]] = r  # a case that was run again keeps its last row
    return list(rows.values())


def build(args, stage):
    rows = last_rows(args.results)
    if not rows:
        raise SystemExit(f"{args.results}: no results")
    criteria = {json.dumps(r.get("criteria", DEFAULT_CRITERIA)) for r in rows}
    if len(criteria) != 1:
        raise SystemExit(f"{args.results}: rows scored with different criteria")
    (stage / "captures").mkdir()
    (stage / "script").mkdir()
    for r in rows:
        r.setdefault("valid", r.get("error") is None)
        r["target"] = r.get("target") or "unknown"
        if not needs_video(r):
            continue
        name = safe_name(r["case"])
        video = args.captures / f"{name}.mp4"
        if (args.captures / name / "info.json").is_file():
            encode(args.captures / name, video)
            shutil.rmtree(args.captures / name)  # the video replaces its frames
        if video.is_file():
            shutil.copyfile(video, stage / "captures" / video.name)
            r["video"] = f"captures/{video.name}"
    shutil.copyfile(args.script, stage / "script" / args.script.name)
    first = rows[0]
    doc = {"schema": rules.SCHEMA, "name": args.name, "task": args.task,
           "policy": {"profile": args.profile or first.get("profile"), "version": args.version or first.get("version")},
           "environment": args.environment or ("sim_jetson" if first.get("transport") == "jetson" else "sim"),
           "script": f"script/{args.script.name}", "criteria": json.loads(criteria.pop()),
           "capture": {"from_start": True, "post_fail_s": rules.POST_FAIL_S}}
    (stage / "eval.json").write_text(json.dumps(doc, ensure_ascii=False, indent=1), encoding="utf-8")
    (stage / "results.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


def show(rep):
    for w in rep.warnings:
        print(f"warning: {w}")
    for e in rep.errors:
        print(f"ERROR: {e}")
    print(f"{len(rep.rows)} cases, {sum(map(rules.failed, rep.rows))} failed: {'NOT accepted' if rep.errors else 'OK'}",
          flush=True)
    return 1 if rep.errors else 0


def pack(args):
    store = args.install / "results" / "evals" if args.install else None
    work = store / ".incoming" if store else args.out.resolve().parent
    work.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix="stage-", dir=work))
    try:
        build(args, stage)
        code = show(rules.check_folder(stage))
        if code:
            return code
        if store:
            from src.services.eval_runs import install, valid_id

            if not valid_id(args.name):
                raise SystemExit(f"{args.name}: not a valid eval id")
            target, old = store / args.name, stage.with_name(stage.name + "-old")
            if target.exists():  # the same run, resumed: its package is made again
                if json.loads((target / "origin.json").read_text(encoding="utf-8")).get("source") != "job":
                    raise SystemExit(f"{target}: an uploaded eval has this name; run under another name")
                target.rename(old)
            try:
                install(stage, target, source="job")
            except BaseException:
                if old.exists() and not target.exists():
                    old.rename(target)
                raise
            shutil.rmtree(old, ignore_errors=True)
            print(f"eval -> {target}", flush=True)
        else:
            tmp = args.out.with_suffix(".part")
            with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as z:
                for f in sorted(p for p in stage.rglob("*") if p.is_file()):
                    z.write(f, f.relative_to(stage).as_posix(),
                            zipfile.ZIP_STORED if f.suffix == ".mp4" else zipfile.ZIP_DEFLATED)
            tmp.replace(args.out)
            print(f"package -> {args.out}", flush=True)
        return 0
    finally:
        shutil.rmtree(stage, ignore_errors=True)


def check(args):
    if args.package.is_dir():
        return show(rules.check_folder(args.package))
    with tempfile.TemporaryDirectory(dir=args.package.resolve().parent) as d, zipfile.ZipFile(args.package) as z:
        z.extractall(d)
        return show(rules.check_folder(Path(d)))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("pack")
    p.add_argument("--results", type=Path, required=True)
    p.add_argument("--captures", type=Path, required=True, help="the --capture folder of the run")
    p.add_argument("--script", type=Path, required=True, help="the script that made the results (kept for reading only)")
    p.add_argument("--name", required=True)
    p.add_argument("--task", default="shop2")
    p.add_argument("--profile", default="", help="policy (default: from the results)")
    p.add_argument("--version", default="", help="policy version (default: from the results)")
    p.add_argument("--environment", default="", choices=("", *rules.ENVIRONMENTS))
    out = p.add_mutually_exclusive_group(required=True)
    out.add_argument("--out", type=Path, help="zip to upload")
    out.add_argument("--install", type=Path, help="data root of this machine's app")
    p.set_defaults(run=pack)
    c = sub.add_parser("check")
    c.add_argument("package", type=Path, help="zip or folder")
    c.set_defaults(run=check)
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    return args.run(args)


if __name__ == "__main__":
    raise SystemExit(main())

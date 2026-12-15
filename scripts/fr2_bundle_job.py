"""Shopkeeper U8 (shop2) FR2 / Gate 2 of a GR00T bundle on an FR2 case file (`shop2_sim.py --fr2-build`).

The web's jobs `POST /api/jobs/simtest` and `POST /api/jobs/gate2` with `bundle` + `cases` run this script:

  FR2 (no --agent-url): the bundle ZIP is unpacked next to it (or the export's own work folder is used), the ONNX bundle
      server (`groot_bundle_policy_server.py`) serves it on localhost, the sim runs every run kind against it.
  Gate 2 (--agent-url): the bundle is already on the Jetson (`jetson_upload_bundle.py`, the step before); the sim sends
      each request to the Jetson and follows the episode over ROS 2.

The case file's scene switches (SHOP2_*, the ones its cases were built with) are set for the sim, so the policy is asked
exactly what the expert did. One results file per run kind, where the web's Shopkeeper FR2 list reads them
(`src/services/shopkeeper_eval.py`): FR2 `logs/eval_simtest_shop2_<label>_<kind>.episodes.jsonl`, Gate 2
`results/jetson_eval_groot_shop2_<label>_<kind>.jsonl`. `--resume` (always on) keeps rows already written.

Benchmark (`--bench <data-root>/benchmarks/shop2/<version>/<split>`, `shop2_sim.py --bench-build`): the suites, items and
arms the web picked, on this machine or the Jetson; one results file `results/shop2_bench_<label>.jsonl` (resumable)
and its report `results/shop2_bench_<label>.md` (`shop2_bench_report.py`).

`--capture head`: every failed case is recorded from its start until 5 s after the failure, in `<results>.captures/`, and
the finished run is put in the web's eval store (`results/evals/<run>`, `eval_package.py`) when it passes the rules.

A case file with "robot": "twinbelt" (49 joints) runs `twinbelt_eval_repeat.py` instead of `shop2_sim.py`: its own scenes and scoring,
always recorded.
"""

import argparse
import json
import os
import socket
import subprocess
import sys
import threading
import time
import zipfile
from pathlib import Path
from mhh_paths import ROOT as STUDIO_ROOT

HERE = Path(__file__).resolve().parent
KINDS = ("single", "chain_expert", "chain_policy")


def bundle_folder(bundle: Path) -> Path:
    """A folder with manifest.json: the bundle itself, the export's work folder of this ZIP, or the ZIP unpacked."""
    if bundle.is_dir():
        if not (bundle / "manifest.json").is_file():
            raise SystemExit(f"{bundle}: no manifest.json")
        return bundle
    with zipfile.ZipFile(bundle) as z:
        manifest = json.loads(z.read("manifest.json"))
        names = {i.filename: i.file_size for i in z.infolist() if not i.is_dir()}
    work, plain = bundle.parent / f".work_export_{bundle.stem}" / "bundle", bundle.with_suffix("")
    unpacked = bundle.parent / ".unpacked" / bundle.stem
    for folder in (work, plain, unpacked):
        m = folder / "manifest.json"
        if m.is_file():
            have = json.loads(m.read_text(encoding="utf-8"))
            same = (have.get("id"), have.get("version"), have.get("sha256")) == (
                manifest.get("id"), manifest.get("version"), manifest.get("sha256"))
            if same and all((folder / n).is_file() and (folder / n).stat().st_size == s for n, s in names.items()):
                print(f"[fr2-job] bundle files: {folder}", flush=True)
                return folder
    print(f"[fr2-job] unpacking {bundle.name} -> {unpacked}", flush=True)
    unpacked.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(bundle) as z:
        for n in names:
            if Path(n).is_absolute() or ".." in Path(n).parts:
                raise SystemExit(f"{bundle.name}: unsafe path {n}")
        z.extractall(unpacked)
    return unpacked


def server_command(manifest, folder, args):
    """GR00T bundles run on ONNX Runtime; a Xiaomi XR-0 bundle needs its own torch environment, which lives in WSL on Windows."""
    if manifest.get("family") != "xr0":
        return [args.policy_python, "-u", str(HERE / "groot_bundle_policy_server.py"), "--bundle", str(folder), "--port",
                str(args.port)]

    def linux(path):
        path = Path(path).resolve()
        return f"/mnt/{path.drive[0].lower()}{path.as_posix()[2:]}" if path.drive else str(path)

    return [*(["wsl", "-d", os.environ.get("STUDIO_XR0_WSL", "Ubuntu-24.04"), "--"] if os.name == "nt" else []),
            "env", f"HF_HOME={linux(args.data_root / 'models' / 'hf_home')}", "HF_HUB_OFFLINE=1", "PYTHONUNBUFFERED=1",
            os.environ.get("STUDIO_XR0_PYTHON", "/root/.venvs/xr0/bin/python"), linux(HERE / "xr0_bundle_policy_server.py"),
            "--bundle", linux(folder), "--port", str(args.port)]


def wait_port(port, proc, timeout):
    t0 = time.time()
    while time.time() - t0 < timeout:
        if proc.poll() is not None:
            raise SystemExit(f"bundle server exited with {proc.returncode}")
        try:
            socket.create_connection(("127.0.0.1", port), timeout=2).close()
            return
        except OSError:
            time.sleep(3)
    raise SystemExit(f"bundle server not up after {timeout:.0f} s")


def encode_captures(shots, stop):
    """Turn every finished recording into its video while the sim goes on, so the web can play it at once."""
    import shutil

    from eval_package import encode

    while True:
        last = stop.is_set()  # one more round after the sim has ended
        for info in sorted(shots.glob("*/info.json")):
            video = shots / f"{info.parent.name}.mp4"
            try:
                encode(info.parent, video)
                shutil.rmtree(info.parent)
            except Exception as exc:  # eval_package.py pack tries again at the end
                print(f"[fr2-job] {info.parent.name}: no video yet ({type(exc).__name__}: {exc})", flush=True)
        if last:
            return
        stop.wait(5)


def policy_camera_args(manifest):
    """shop2_sim.py flags for the bundle's image inputs: the cameras in manifest order and, for camera1_depth, the grey
    scale of the training data (manifest sources, written by the export from the dataset's meta/sources.json)."""
    cams = [c["key"] for c in manifest.get("cameras", [])] or ["camera1"]
    out = ["--agent-cameras", ",".join(cams)]
    if "camera1_depth" in cams:
        feature = manifest.get("sources", {}).get("features", {}).get("observation.images.camera1_depth", {})
        enc = feature.get("encoding", {})
        if enc and (enc.get("type") != "grey_video" or enc.get("near") != "white"):
            raise SystemExit(f"camera1_depth encoding {enc} is not the grey video (near = white) shop2_sim.py renders")
        if "range_m" in enc:
            out += ["--depth-range", ",".join(str(float(x)) for x in enc["range_m"])]
        if "min_valid_m" in enc:
            out += ["--depth-min-valid", str(float(enc["min_valid_m"]))]
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bundle", type=Path, required=True, help="bundle ZIP (or folder) under <data-root>/bundles")
    ap.add_argument("--cases", type=Path, help="FR2 case file (shop2_sim.py --fr2-build)")
    ap.add_argument("--bench", type=Path, help="benchmark split folder (manifest.json + scenes/), instead of --cases")
    ap.add_argument("--bench-suites", default="", help="benchmark: suites to run (default: all of the split)")
    ap.add_argument("--bench-items", default="", help="benchmark: only these items (default: all)")
    ap.add_argument("--bench-arms", default="", help="benchmark: only these arms (default: both)")
    ap.add_argument("--bench-limit", type=int, default=0, help="benchmark: at most this many scenes per suite")
    ap.add_argument("--kinds", default="single", help="comma list of " + ", ".join(KINDS))
    ap.add_argument("--label", required=True, help="run name in the results file names")
    ap.add_argument("--data-root", type=Path, required=True)
    ap.add_argument("--isaac-python", required=True)
    ap.add_argument("--policy-python", default=sys.executable, help="python with onnxruntime + tokenizers (FR2)")
    ap.add_argument("--sim-script", type=Path, default=HERE / "shop2_sim.py")
    ap.add_argument("--port", type=int, default=5567)
    ap.add_argument("--episode-seconds", type=float, default=36.0)
    ap.add_argument("--exec-steps", type=int, default=16)
    ap.add_argument("--agent-url", default="", help="Gate 2: Jetson base URL up to /api/vla")
    ap.add_argument("--agent-profile", default="", help="Gate 2: bundle id on the Jetson (default: the manifest id)")
    ap.add_argument("--agent-version", default="", help="Gate 2: bundle version (default: the manifest version)")
    ap.add_argument("--capture", default="", help="record failed cases with these views: head or head,outside (empty: off)")
    ap.add_argument("--main-criteria", default="", help="shop2_sim.py --main-criteria (empty: all)")
    ap.add_argument("--extra-criteria", default="", help="shop2_sim.py --extra-criteria")
    args = ap.parse_args()

    if bool(args.cases) == bool(args.bench):
        raise SystemExit("give --cases or --bench")
    kinds = [k for k in args.kinds.split(",") if k] if args.cases else ["bench"]
    if args.cases and (not kinds or not set(kinds) <= set(KINDS)):
        raise SystemExit(f"--kinds: {', '.join(KINDS)}")
    cases = json.loads((args.cases or args.bench / "manifest.json").read_text(encoding="utf-8"))
    scene = cases["scene"]
    twinbelt = cases.get("robot") == "twinbelt"
    if twinbelt:
        if args.agent_url or args.main_criteria:
            raise SystemExit("TwinBelt scenes: on this machine only, with the criteria of the scene file")
        args.sim_script = HERE / "twinbelt_eval_repeat.py"
        args.episode_seconds = float(cases["episode_seconds"])
        args.capture = args.capture or "head"
    env = {**os.environ, **cases.get("switches", {}), "PYTHONIOENCODING": "utf-8", "PYTHONUNBUFFERED": "1"}
    for k in [k for k in env if k.startswith("SHOP2_") and k not in cases.get("switches", {})]:
        del env[k]  # only the case file's switches: a stray SHOP2_* of the server would change the scene
    if twinbelt:
        env["TWINBELT_EVAL_CASES"] = str(args.cases)
    if args.bundle.is_dir():
        manifest = json.loads((args.bundle / "manifest.json").read_text(encoding="utf-8"))
    else:
        with zipfile.ZipFile(args.bundle) as z:
            manifest = json.loads(z.read("manifest.json"))
    profile = args.agent_profile or manifest["id"]
    version = args.agent_version or manifest["version"]

    sim_common = [args.isaac_python, str(args.sim_script), "--headless", "--counter-top", str(scene["counter_top_m"]),
                  "--layout", scene["layout"], "--episode-seconds", str(args.episode_seconds),
                  "--exec-steps", str(args.exec_steps), "--agent-profile", profile, "--agent-version", version,
                  *([] if twinbelt else ["--resume"]), *policy_camera_args(manifest)]
    if args.bench:
        sim_common += ["--bench", str(args.bench), "--bench-suites", args.bench_suites, "--bench-items",
                       args.bench_items, "--bench-arms", args.bench_arms, "--bench-limit", str(args.bench_limit)]
    elif not twinbelt:
        sim_common += ["--fr2-cases", str(args.cases)]
    if args.main_criteria:
        sim_common += ["--main-criteria", args.main_criteria, "--extra-criteria", args.extra_criteria]
    server = None
    if args.agent_url:
        out_dir, pattern = args.data_root / "results", "jetson_eval_groot_shop2_{label}_{kind}.jsonl"
        sim_common += ["--agent-url", args.agent_url]
    else:
        folder = bundle_folder(args.bundle)
        out_dir, pattern = args.data_root / "logs", "eval_simtest_shop2_{label}_{kind}.episodes.jsonl"
        sim_common += ["--port", str(args.port), *([] if twinbelt else ["--fr2-bundle", str(folder)])]
        log = open(args.data_root / "logs" / f"simtest_shop2_{args.label}_server.log", "a", encoding="utf-8")
        server = subprocess.Popen(server_command(manifest, folder, args), cwd=str(HERE), stdout=log, stderr=subprocess.STDOUT,
                                  stdin=subprocess.PIPE, env=env)
        print(f"[fr2-job] bundle server {profile} {version} on port {args.port} (log {log.name})", flush=True)
        wait_port(args.port, server, 900)
    if args.bench:
        out_dir, pattern = args.data_root / "results", "shop2_bench_{label}.jsonl"
    out_dir.mkdir(parents=True, exist_ok=True)
    code = 0
    try:
        for kind in kinds:
            res = out_dir / pattern.format(label=args.label, kind=kind)
            print(f"[fr2-job] {kind}: {res}", flush=True)
            extra = [] if kind == "bench" or twinbelt else ["--fr2-kinds", kind]
            shots = res.with_name(res.name.removesuffix(".jsonl").removesuffix(".episodes") + ".captures")
            if args.capture:
                extra += ["--capture", str(shots), "--capture-cams", args.capture]
            stop = threading.Event()
            encoder = threading.Thread(target=encode_captures, args=(shots, stop), daemon=True)
            if args.capture:
                encoder.start()
            try:
                code = subprocess.call(sim_common + extra + ["--results-json", str(res)], cwd=str(HERE), env=env)
            finally:
                stop.set()
                if encoder.is_alive():
                    encoder.join()
            if code != 0:
                print(f"[fr2-job] sim exited with {code} on {kind}", flush=True)
                break
            rows = [json.loads(line) for line in res.read_text(encoding="utf-8").splitlines() if line.strip()]
            valid = [r for r in rows if r.get("valid")]
            print(f"[fr2-job] {kind}: {sum(r['success'] for r in valid)}/{len(valid)} successful, "
                  f"{len(rows) - len(valid)} invalid", flush=True)
            if kind == "bench" and rows:
                subprocess.call([sys.executable, str(HERE / "shop2_bench_report.py"), "--results", str(res), "--out",
                                 str(res.with_suffix(".md"))], cwd=str(HERE))
            if args.capture and rows:
                name = shots.name.removesuffix(".captures")
                # the app's own Python: eval_package.py --install uses src.services (the videos are encoded already)
                web = STUDIO_ROOT / ".venv" / "Scripts" / "python.exe"
                if subprocess.call([str(web) if web.is_file() else args.policy_python, str(HERE / "eval_package.py"), "pack", "--results", str(res),
                                    "--captures", str(shots), "--script", str(args.sim_script), "--name", name,
                                    "--profile", profile, "--version", version, "--install", str(args.data_root)],
                                   cwd=str(HERE), env=env):
                    print(f"[fr2-job] {name} is NOT in the eval list of the web (see the errors above); the results in "
                          f"{res} are complete", flush=True)
    finally:
        if server is not None and server.poll() is None:
            server.kill()
    return code


if __name__ == "__main__":
    raise SystemExit(main())

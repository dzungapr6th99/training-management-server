"""Đo một bundle ONNX trên Jetson qua SSH (ADR-025): dựng engine TensorRT, đo độ trễ, so độ khớp FP16 với FP32.

Chạy trên máy trong lab cùng mạng với Jetson (runner có `[jetson]` trong config.toml); Jetson không nối server, chỉ cần
SSH bằng khóa và TensorRT của JetPack (`/usr/src/tensorrt/bin/trtexec`, gói `libnvinfer-bin`). Mọi file trên Jetson nằm
trong `~/p005-bench/` (đổi bằng `--remote-dir`).

Các bước:
1. Chép bundle (manifest.json + policy.onnx) sang Jetson, bỏ qua nếu bản cùng sha256 đã có.
2. Dựng engine FP16 (và FP32 `--noTF32` khi so độ khớp). Input có độ dài động (`input_ids` / `attention_mask` của
   TurboVLA) dùng một optimization profile cho cả dải độ dài, không đệm câu lệnh: đệm làm token đệm bị che cả hàng chú ý.
   Engine lưu theo sha256 của ONNX + cờ, dựng lại chỉ khi đổi.
3. Đo p50 / p95 / p99 bằng `trtexec` ở từng độ dài trong `--lengths`.
4. Có `--obs-dir` (quan sát thật chuẩn bị như robot-agent: `obs.json` + `<i>_<camera>.bin`): chạy cả hai engine trên cùng
   input, đổi độ lệch ra đơn vị khớp bằng `std` của action trong manifest.

Kết quả ghi ra `--out` (JSON); runner gửi kèm khi báo xong job, server lưu Neon. Chỉ dùng thư viện chuẩn ở máy chạy;
phần so độ khớp chạy trên Jetson cần numpy (có sẵn trong JetPack).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shlex
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

TRTEXEC = "/usr/src/tensorrt/bin/trtexec"
DYNAMIC_TEXT_INPUTS = ("input_ids", "attention_mask")
LATENCY_RE = re.compile(
    r"\] Latency: min = ([\d.]+) ms, max = ([\d.]+) ms, mean = ([\d.]+) ms.*?percentile\(50%\) = ([\d.]+) ms, "
    r"percentile\(95%\) = ([\d.]+) ms, percentile\(99%\) = ([\d.]+) ms"
)


class BenchError(RuntimeError):
    pass


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def graph_of(manifest: dict[str, Any]) -> tuple[str, list[str]]:
    """File ONNX và tên input của bundle một graph. Bundle nhiều graph (SmolVLA encoder + denoise) chưa hỗ trợ."""
    graphs = manifest.get("graphs") or {}
    if len(graphs) != 1:
        raise BenchError(f"Bundle có {len(graphs)} graph; jetson_bench mới đo bundle một graph (ACT, TurboVLA)")
    g = next(iter(graphs.values()))
    return str(g["file"]), list((g.get("inputs") or {}).values())


def profile_flags(inputs: list[str], lengths: list[int]) -> list[str]:
    """Cờ optimization profile cho input văn bản độ dài động; model không có input văn bản thì không cần."""
    text = [n for n in DYNAMIC_TEXT_INPUTS if n in inputs]
    if not text:
        return []
    lo, hi = min(lengths), max(lengths)
    opt = sorted(lengths)[len(lengths) // 2]
    shape = lambda n: ",".join(f"{name}:1x{n}" for name in text)  # noqa: E731
    return [f"--minShapes={shape(lo)}", f"--optShapes={shape(opt)}", f"--maxShapes={shape(hi)}"]


def shapes_flag(inputs: list[str], length: int) -> list[str]:
    text = [n for n in DYNAMIC_TEXT_INPUTS if n in inputs]
    return [f"--shapes={','.join(f'{n}:1x{length}' for n in text)}"] if text else []


def parse_latency(log: str) -> dict[str, float]:
    m = LATENCY_RE.search(log)
    if not m:
        raise BenchError("Không đọc được dòng Latency trong log trtexec")
    keys = ("min_ms", "max_ms", "mean_ms", "p50_ms", "p95_ms", "p99_ms")
    return {k: round(float(v), 3) for k, v in zip(keys, m.groups(), strict=True)}


class Remote:
    def __init__(self, target: str, key: str | None, remote_dir: str, timeout: float):
        self.target, self.remote_dir, self.timeout = target, remote_dir, timeout
        self.opts = ["-o", "BatchMode=yes", "-o", "ConnectTimeout=10", "-o", "ServerAliveInterval=30"]
        if key:
            self.opts += ["-i", str(Path(key).expanduser())]

    def run(self, command: str, timeout: float | None = None) -> str:
        p = subprocess.run(["ssh", *self.opts, self.target, command], capture_output=True, text=True,
                           timeout=timeout or self.timeout)
        if p.returncode != 0:
            raise BenchError(f"ssh lỗi ({p.returncode}): {command[:120]}\n{(p.stderr or p.stdout)[-800:]}")
        return p.stdout

    def put(self, local: Path, remote: str) -> None:
        p = subprocess.run(["scp", "-q", *self.opts, str(local), f"{self.target}:{remote}"], capture_output=True,
                           text=True, timeout=self.timeout)
        if p.returncode != 0:
            raise BenchError(f"scp lỗi: {local.name}\n{p.stderr[-500:]}")

    def put_dir(self, local: Path, remote: str) -> None:
        p = subprocess.run(["scp", "-q", "-r", *self.opts, str(local), f"{self.target}:{remote}"],
                           capture_output=True, text=True, timeout=self.timeout)
        if p.returncode != 0:
            raise BenchError(f"scp lỗi: {local.name}\n{p.stderr[-500:]}")


def device_info(r: Remote) -> dict[str, Any]:
    out = r.run(
        "tr -d '\\0' < /proc/device-tree/model; echo; head -1 /etc/nv_tegra_release; "
        f"{TRTEXEC} --version 2>&1 | grep -o 'TensorRT v[0-9]*' | head -1; free -m | awk 'NR==2{{print $2}}'"
    ).splitlines()
    out += [""] * 4
    return {"model": out[0].strip(), "l4t": out[1].strip().lstrip("# "), "tensorrt": out[2].strip(),
            "ram_mb": int(out[3]) if out[3].strip().isdigit() else None}


PARITY_REMOTE = r'''
import json, re, subprocess, sys, numpy as np
bundle, obs_dir, e32, e16, trtexec = sys.argv[1:6]
man = json.load(open(f"{bundle}/manifest.json"))
g = next(iter(man["graphs"].values())); names = g["inputs"]
cams = [c["key"] for c in man.get("cameras", [])]
sm, ss = (np.array(man["normalization"]["state"][k], np.float32) for k in ("mean", "std"))
ast = np.array(man["normalization"]["action"]["std"], np.float64)
vocab = json.load(open(f"{bundle}/tokenizer.json"))["model"]["vocab"] if "input_ids" in names.values() else None
def tok(text):  # WordPiece BERT uncased, đủ cho câu lệnh tiếng Anh của tác vụ
    ids = [vocab["[CLS]"]]
    for w in re.findall(r"\w+|[^\w\s]", text.lower()):
        first = True
        while w:
            for j in range(len(w), 0, -1):
                piece = w[:j] if first else "##" + w[:j]
                if piece in vocab: ids.append(vocab[piece]); w = w[j:]; first = False; break
            else: ids.append(vocab["[UNK]"]); break
    return ids + [vocab["[SEP]"]]
def run(engine, files, L):
    cmd = [trtexec, f"--loadEngine={engine}", "--iterations=1", "--warmUp=0", "--avgRuns=1", "--exportOutput=out.json",
           "--loadInputs=" + ",".join(f"{k}:{v}" for k, v in files.items())]
    if L: cmd.append("--shapes=" + ",".join(f"{n}:1x{L}" for n in ("input_ids", "attention_mask") if n in names.values()))
    o = subprocess.run(cmd, capture_output=True, text=True)
    if "PASSED" not in o.stdout: print(o.stdout[-800:], file=sys.stderr); sys.exit(2)
    r = json.load(open("out.json"))[0]
    return np.array(r["values"], np.float64).reshape([int(d) for d in r["dimensions"].split("x")])
rows = []
for i, p in enumerate(json.load(open(f"{obs_dir}/obs.json"))):
    ((np.array(p["state"], np.float32) - sm) / ss).astype(np.float32).reshape(1, -1).tofile("state.bin")
    files = {names["state"]: "state.bin"}
    for c in cams: files[names[f"image_{c}"]] = f"{obs_dir}/{i}_{c}.bin"
    L = 0
    if vocab:
        ids = tok(p["task"]); L = len(ids)
        np.array([ids], np.int64).tofile("ids.bin"); np.ones((1, L), np.int64).tofile("mask.bin")
        files[names["input_ids"]] = "ids.bin"; files[names["attention_mask"]] = "mask.bin"
    a32, a16 = run(e32, files, L), run(e16, files, L)
    d = np.abs(a16 - a32).reshape(-1, len(ast)) * ast
    rows.append({"index": i, "tokens": L, "finite": bool(np.isfinite(a16).all()),
                 "max_abs": d.max(axis=0).tolist(), "first_step_max_abs": d[0].tolist()})
print(json.dumps(rows))
'''


def bench(args: argparse.Namespace) -> dict[str, Any]:
    bundle = Path(args.bundle_dir).expanduser().resolve()
    manifest = json.loads((bundle / "manifest.json").read_text(encoding="utf-8"))
    onnx_file, inputs = graph_of(manifest)
    onnx = bundle / onnx_file
    digest = sha256_file(onnx)
    expected = (manifest.get("sha256") or {}).get(onnx_file)
    if expected and expected != digest:
        raise BenchError(f"sha256 của {onnx_file} không khớp manifest")
    lengths = sorted({int(x) for x in args.lengths.split(",")}) if any(n in inputs for n in DYNAMIC_TEXT_INPUTS) else [0]
    r = Remote(args.ssh, args.key, args.remote_dir, args.timeout)
    home = r.run('printf %s "$HOME"').strip()
    rd = args.remote_dir if args.remote_dir.startswith("/") else f"{home}/{args.remote_dir}"  # mọi đường dẫn tuyệt đối
    rb = f"{rd}/bundles/{manifest.get('id', 'bundle')}-{digest[:12]}"
    t0 = time.monotonic()
    info = device_info(r)
    r.run(f"mkdir -p {shlex.quote(rb)} {shlex.quote(rd)}/engines")
    have = r.run(f"sha256sum {shlex.quote(rb + '/' + onnx_file)} 2>/dev/null | cut -c1-64 || true").strip()
    if have != digest:
        print(f"[jetson_bench] chép bundle {onnx.stat().st_size >> 20} MB sang {args.ssh}:{rb}", flush=True)
        for f in [onnx, bundle / "manifest.json", *([bundle / "tokenizer.json"] if (bundle / "tokenizer.json").exists() else [])]:
            r.put(f, f"{rb}/{f.name}")
    prof = profile_flags(inputs, [x for x in lengths if x]) if lengths != [0] else []
    tag = hashlib.sha256((" ".join(prof)).encode()).hexdigest()[:8]

    def engine(precision: str) -> str:
        path = f"{rd}/engines/{digest[:12]}-{precision}-{tag}.engine"
        if r.run(f"test -f {shlex.quote(path)} && echo yes || true").strip() == "yes":
            return path
        flags = ["--fp16"] if precision == "fp16" else ["--noTF32"]
        print(f"[jetson_bench] dựng engine {precision} (vài phút lần đầu)", flush=True)
        cmd = [TRTEXEC, f"--onnx={rb}/{onnx_file}", *flags, *prof, *shapes_flag(inputs, max(lengths)),
               f"--saveEngine={path}", "--skipInference"]
        r.run(" ".join(shlex.quote(c) for c in cmd) + " > /dev/null 2>&1 || "
              "{ echo dựng engine lỗi; exit 3; }", timeout=args.build_timeout)
        return path

    result: dict[str, Any] = {"schema": "jetson-bench-v1", "bundle_id": manifest.get("id"),
                              "bundle_version": manifest.get("version"), "onnx_sha256": digest, "device": info,
                              "profile": prof, "latency": {},
                              # ADR-026: ngưỡng độ trễ tính từ kế hoạch H bước, chạy k bước ở control_hz của bundle
                              "timing": {k: manifest.get(k) for k in ("control_hz", "chunk_size", "exec_steps")},
                              "latency_scope": "engine"}  # trtexec: riêng engine TensorRT, không gồm chuẩn bị ảnh / ROS
    e16 = engine("fp16")
    for length in lengths:
        cmd = [TRTEXEC, f"--loadEngine={e16}", *shapes_flag(inputs, length), "--warmUp=1000",
               f"--iterations={args.iterations}", "--percentile=50,95,99"]
        log = r.run(" ".join(shlex.quote(c) for c in cmd) + " 2>&1")
        key = str(length) if length else "static"
        result["latency"][key] = parse_latency(log)
        print(f"[jetson_bench] fp16 {key}: p95 {result['latency'][key]['p95_ms']} ms", flush=True)
    result["p95_ms"] = max(v["p95_ms"] for v in result["latency"].values())
    if args.obs_dir:
        obs = Path(args.obs_dir).expanduser().resolve()
        e32 = engine("fp32")
        ro = f"{rd}/obs-{hashlib.sha256(str(obs).encode()).hexdigest()[:8]}"
        r.run(f"rm -rf {shlex.quote(ro)}")
        r.put_dir(obs, ro)
        script = Path(args.work_dir).expanduser() / "parity_remote.py"
        script.write_text(PARITY_REMOTE, encoding="utf-8")
        r.put(script, f"{rd}/parity_remote.py")
        rows = json.loads(r.run(f"cd {shlex.quote(rd)} && python3 parity_remote.py {shlex.quote(rb)} {shlex.quote(ro)} "
                                f"{shlex.quote(e32)} {shlex.quote(e16)} {TRTEXEC}", timeout=args.build_timeout))
        names = (manifest.get("joint_map") or {}).get("action") or []
        worst = [max(row["max_abs"][k] for row in rows) for k in range(len(rows[0]["max_abs"]))]
        result["parity"] = {"observations": len(rows), "all_finite": all(row["finite"] for row in rows),
                            "max_abs_by_channel": dict(zip(names or map(str, range(len(worst))), worst, strict=False)),
                            "first_step_max_abs": max(max(row["first_step_max_abs"]) for row in rows), "rows": rows}
    result["wall_seconds"] = round(time.monotonic() - t0, 1)
    return result


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    p.add_argument("--bundle-dir", required=True)
    p.add_argument("--ssh", required=True, help="user@host của Jetson")
    p.add_argument("--key", default=None, help="khóa SSH riêng cho việc đo")
    p.add_argument("--remote-dir", default="p005-bench")
    p.add_argument("--lengths", default="2,8,16,32", help="độ dài câu lệnh (token) để đo; profile lấy min / giữa / max")
    p.add_argument("--iterations", type=int, default=200)
    p.add_argument("--obs-dir", default=None, help="quan sát thật để so độ khớp FP16 với FP32")
    p.add_argument("--work-dir", default=".")
    p.add_argument("--timeout", type=float, default=900)
    p.add_argument("--build-timeout", type=float, default=1800)
    p.add_argument("--out", required=True)
    args = p.parse_args(argv)
    try:
        result = bench(args)
    except (BenchError, subprocess.TimeoutExpired, OSError, KeyError, ValueError) as exc:
        print(f"[jetson_bench] lỗi: {exc}", file=sys.stderr)
        return 1
    Path(args.out).write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"[jetson_bench] xong: p95 {result['p95_ms']} ms" + (
        f", lệch lớn nhất {max(result['parity']['max_abs_by_channel'].values()):.4f}" if "parity" in result else ""))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

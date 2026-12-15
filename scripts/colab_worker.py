"""Google Colab remote worker cho P-005 Studio.

Chạy trên Colab GPU để tự động nhận job train (`target='colab'`) từ backend local qua Cloudflare Tunnel:
  1. Poll `POST /api/colab/jobs/claim`
  2. Tải & cache dataset (+ checkpoint cha nếu train tiếp) từ `/api/colab/.../bundle`
  3. Chạy `lerobot-train` (hoặc `scripts/phase_train.py` nếu bật phase sampling) trên GPU Colab; train trên một phần
     episode thì `--dataset.root` là thư mục riêng của run với `meta/stats.json` = stats các episode train (server tính,
     gửi kèm job trong `train_stats`), xóa khi xong
  4. Stream log về `/api/colab/jobs/{id}/log`
  5. Nén `outputs/<run_name>` gửi về `POST /api/colab/jobs/{id}/upload` và báo `POST /api/colab/jobs/{id}/finish`
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any


def api_json(
    base_url: str,
    token: str,
    method: str,
    path: str,
    body: dict[str, Any] | None = None,
    timeout: int = 60,
) -> dict[str, Any]:
    url = base_url.rstrip("/") + path
    data = json.dumps(body).encode("utf-8") if body is not None else None
    headers = {
        "Authorization": f"Bearer {token}",
        "User-Agent": "P005-Colab-Worker/1.0",
    }
    if data is not None:
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def download_and_extract(base_url: str, token: str, path: str, dest_dir: Path) -> None:
    url = base_url.rstrip("/") + path
    req = urllib.request.Request(
        url,
        headers={"Authorization": f"Bearer {token}", "User-Agent": "P005-Colab-Worker/1.0"},
    )
    with tempfile.NamedTemporaryFile(suffix=".tar.gz", delete=False) as tf:
        tmp = Path(tf.name)
    try:
        with urllib.request.urlopen(req, timeout=600) as resp, open(tmp, "wb") as out:
            shutil.copyfileobj(resp, out, length=1024 * 1024)
        dest_dir.mkdir(parents=True, exist_ok=True)
        with tarfile.open(tmp, "r:gz") as tar:
            tar.extractall(dest_dir)
    finally:
        tmp.unlink(missing_ok=True)


PART_BYTES = 64 * 1024 * 1024  # Cloudflare Tunnel (free) trả 413 cho body > 100 MB


def upload_archive(base_url: str, token: str, job_id: int, tar_path: Path) -> None:
    """Gửi archive theo từng phần 64 MB (`upload-part`, mỗi phần thử lại 3 lần), rồi `upload-complete` kiểm sha256."""
    import hashlib

    import requests

    headers = {
        "Authorization": f"Bearer {token}",
        "Content-Type": "application/octet-stream",
        "User-Agent": "P005-Colab-Worker/1.0",
    }
    size = tar_path.stat().st_size
    total = max(1, -(-size // PART_BYTES))
    h = hashlib.sha256()
    base = base_url.rstrip("/") + f"/api/colab/jobs/{job_id}"
    with open(tar_path, "rb") as fh:
        for i in range(total):
            data = fh.read(PART_BYTES)
            h.update(data)
            for attempt in range(3):
                try:
                    resp = requests.post(f"{base}/upload-part", params={"index": i, "total": total},
                                         headers=headers, data=data, timeout=600)
                    resp.raise_for_status()
                    break
                except Exception as exc:
                    if attempt == 2:
                        raise RuntimeError(f"upload phần {i + 1}/{total} lỗi: {exc}") from exc
                    time.sleep(5 * (attempt + 1))
            post_log(base_url, token, job_id, f"[colab] Đã gửi phần {i + 1}/{total} ({size / 1e6:.0f} MB tổng)")
    api_json(base_url, token, "POST", f"/api/colab/jobs/{job_id}/upload-complete",
             {"total": total, "size": size, "sha256": h.hexdigest()}, timeout=1800)


def upload_outputs(base_url: str, token: str, job_id: int, run_name: str, out_dir: Path) -> None:
    """Nén `outputs/<run_name>` (gzip mức 1: safetensors gần như không nén được) rồi gửi theo từng phần."""
    if not out_dir.is_dir() or not any(out_dir.iterdir()):
        raise RuntimeError(f"không có thư mục kết quả {out_dir}")
    post_log(base_url, token, job_id, "[colab] Đang nén và gửi checkpoints về server...")
    with tempfile.NamedTemporaryFile(prefix=f"{run_name}_", suffix=".tar.gz", delete=False) as tf:
        archive = Path(tf.name)
    try:
        with tarfile.open(archive, "w:gz", compresslevel=1) as tar:
            for item in out_dir.iterdir():
                tar.add(item, arcname=item.name)
        upload_archive(base_url, token, job_id, archive)
    finally:
        archive.unlink(missing_ok=True)


def post_log(base_url: str, token: str, job_id: int, text: str) -> None:
    if not text.strip():
        return
    try:
        api_json(base_url, token, "POST", f"/api/colab/jobs/{job_id}/log", {"text": text}, timeout=15)
    except Exception as exc:
        print(f"[colab-worker] log push warning: {exc}", flush=True)


def ensure_dataset(base_url: str, token: str, root: Path, dataset_id: str, job_id: int) -> Path:
    ds_dir = root / "datasets" / "lerobot" / dataset_id
    if (ds_dir / "meta" / "info.json").is_file():
        post_log(base_url, token, job_id, f"[colab] Dùng dataset cache: {ds_dir}")
        return ds_dir
    post_log(base_url, token, job_id, f"[colab] Đang tải dataset '{dataset_id}' từ server...")
    parent = root / "datasets" / "lerobot"
    download_and_extract(base_url, token, f"/api/colab/datasets/{urllib.parse.quote(dataset_id)}/bundle", parent)
    return ds_dir


def ensure_parent_checkpoint(base_url: str, token: str, root: Path, init_model_id: str, job_id: int) -> Path:
    safe = init_model_id.replace("/", "_")
    ckpt_parent = root / "parent_checkpoints" / safe
    ckpt_dir = ckpt_parent / "pretrained_model"
    if (ckpt_dir / "config.json").is_file():
        post_log(base_url, token, job_id, f"[colab] Dùng checkpoint cha cache: {ckpt_dir}")
        return ckpt_dir
    post_log(base_url, token, job_id, f"[colab] Đang tải checkpoint cha '{init_model_id}'...")
    encoded = urllib.parse.quote(init_model_id, safe="/")
    download_and_extract(base_url, token, f"/api/colab/models/{encoded}/bundle", ckpt_parent)
    return ckpt_dir


TRAIN_ROOT_MARKER = ".train_root.json"  # như src/services/train_stats.py: chỉ thư mục có file này mới bị xóa


def make_train_root(ds_dir: Path, stats: dict[str, Any], dest: Path) -> Path:
    """Dataset root riêng của run (như `src/services/train_stats.prepare_train_root` ở backend): `meta/` chép từ dataset
    cache với `stats.json` = stats của các episode train (server tính, gửi kèm job), mọi mục khác là symlink tới cache.
    lerobot đọc stats từ `<dataset.root>/meta/stats.json`, nên normalizer không gồm episode ngoài phần train."""
    remove_train_root(dest)
    dest.mkdir(parents=True)
    (dest / TRAIN_ROOT_MARKER).write_text(json.dumps({"dataset_root": str(ds_dir)}), encoding="utf-8")
    shutil.copytree(ds_dir / "meta", dest / "meta", ignore=shutil.ignore_patterns("stats.json"))
    (dest / "meta" / "stats.json").write_text(json.dumps(stats, indent=1), encoding="utf-8")
    for item in ds_dir.iterdir():
        if item.name != "meta":
            os.symlink(item.resolve(), dest / item.name, target_is_directory=item.is_dir())
    return dest


def remove_train_root(dest: Path) -> None:
    """Gỡ symlink (không đi vào trong, dataset cache không bị đụng), xóa bản chép `meta/`. Không có file đánh dấu thì
    không xóa gì."""
    if not (dest / TRAIN_ROOT_MARKER).is_file():
        return
    for item in dest.iterdir():
        if item.is_symlink() or item.is_file():
            item.unlink()
        elif item.name == "meta":
            shutil.rmtree(item)
        else:
            os.rmdir(item)  # thư mục thật còn nội dung: báo lỗi, không xóa
    dest.rmdir()


def _clear_features_copy(src: Path, out: Path) -> Path:
    """Giống `StudioJobs.dataset_features_base`: bản của base có `input_features` / `output_features` rỗng, để LeRobot
    lấy feature (camera, số chiều state) từ dataset. Base gốc khai camera1..3 của SO-100 nên train thẳng trên nó báo
    `Feature mismatch ... Missing features / Extra features`."""
    cfg = json.loads((src / "config.json").read_text(encoding="utf-8"))
    cfg["input_features"], cfg["output_features"] = {}, {}
    out.mkdir(parents=True, exist_ok=True)
    for f in src.iterdir():
        if f.is_file() and f.suffix in (".safetensors", ".json") and f.name != "config.json":
            shutil.copy2(f, out / f.name)
    (out / "config.json").write_text(json.dumps(cfg, indent=4), encoding="utf-8")
    return out


def ensure_smolvla_base(base_url: str, token: str, root: Path, init: str | None, job_id: int) -> Path:
    """Base SmolVLA đúng như job local (`params.init` do server tính trong `build_train`):
    - `models/smolvla_base_dataset_features` (base gốc, feature lấy từ dataset): tải `lerobot/smolvla_base` từ Hub rồi
      xoá feature, cache ở `<data_root>/models/`;
    - base đã chuyển cho robot (vd `models/smolvla_base_humanoid`): tải bundle từ server."""
    name = Path(init or "models/smolvla_base_dataset_features").name
    out = root / "models" / name
    if (out / "config.json").is_file():
        post_log(base_url, token, job_id, f"[colab] Dùng base SmolVLA cache: {out}")
        return out
    if name in ("smolvla_base_dataset_features", "smolvla_base"):
        from huggingface_hub import snapshot_download

        post_log(base_url, token, job_id, "[colab] Tải lerobot/smolvla_base từ Hub, xoá input/output_features...")
        src = Path(snapshot_download(repo_id="lerobot/smolvla_base", repo_type="model"))
        return _clear_features_copy(src, root / "models" / "smolvla_base_dataset_features")
    post_log(base_url, token, job_id, f"[colab] Đang tải base SmolVLA '{name}' từ server...")
    download_and_extract(base_url, token, f"/api/colab/bases/{urllib.parse.quote(name)}/bundle", root / "models")
    return out


def build_train_command(
    job: dict[str, Any],
    root: Path,
    ds_dir: Path,
    parent_ckpt: Path | None,
    phase_train_script: Path | None,
    num_workers: int,
    smolvla_base: Path | None = None,
) -> tuple[list[str], Path]:
    params = job["params"]
    run_name = str(params["run"])
    dataset_id = str(params["dataset"])
    model_type = str(params.get("model", "act")).lower()
    runner = str(params.get("runner") or "lerobot")
    steps = int(params["steps"])
    batch_size = int(params.get("batch_size", 8))
    hp = params.get("hyperparams") if isinstance(params.get("hyperparams"), dict) else {}
    save_freq = int(params.get("save_freq") or hp.get("save_steps") or max(1, min(steps, 10000)))
    lr = params.get("lr") if params.get("lr") is not None else hp.get("lr")
    episodes = params.get("episodes")
    cli_args = [str(a) for a in (params.get("cli_args") or [])]

    out_dir = root / "outputs" / run_name
    if out_dir.exists():
        shutil.rmtree(out_dir)

    if runner == "groot_native":
        groot_repo = Path(os.environ.get("STUDIO_GROOT_REPO") or "/content/Isaac-GR00T")
        launcher = groot_repo / "gr00t/experiment/launch_finetune.py"
        groot_base = Path(os.environ.get("STUDIO_GROOT_BASE") or (root / "models" / "GR00T-N1.7-3B"))
        if not launcher.is_file():
            raise ValueError(
                f"Colab worker chạy GR00T cần cài Isaac-GR00T tại {groot_repo} (hoặc đặt biến STUDIO_GROOT_REPO)."
            )
        prep_dir = root / "datasets" / "groot" / dataset_id
        if (prep_dir / "meta/modality.json").is_file():
            groot_ds = (
                make_train_root(prep_dir, job["train_stats"], root / "train_roots" / f"{run_name}_groot")
                if job.get("train_stats")
                else prep_dir
            )
        else:
            groot_ds = ds_dir
        groot_py = os.environ.get("STUDIO_GROOT_PYTHON") or sys.executable
        tail = cli_args or [
            "--num-gpus=1",
            "--no-tune-diffusion-model",
            f"--global-batch-size={batch_size}",
            "--shard-size=64",
            "--dataloader-num-workers=2",
            f"--max-steps={steps}",
            f"--save-steps={min(steps, save_freq)}",
        ]
        cmd = [
            groot_py,
            str(launcher),
            "--base-model-path",
            str(groot_base),
            "--dataset-path",
            str(groot_ds),
            "--embodiment-tag",
            "NEW_EMBODIMENT",
            *tail,
            "--output-dir",
            str(out_dir),
        ]
        return cmd, out_dir

    emitted_keys = {a.split("=", 1)[0] for a in cli_args}
    common = [
        f"--dataset.repo_id=local/{dataset_id}",
        f"--dataset.root={ds_dir}",
        "--dataset.video_backend=pyav",
        "--policy.push_to_hub=false",
        f"--log_freq={max(1, min(200, steps // 10))}",
        "--wandb.enable=false",
        f"--output_dir={out_dir}",
        f"--job_name={run_name}",
    ]
    if "--batch_size" not in emitted_keys:
        common.append(f"--batch_size={batch_size}")
    if "--num_workers" not in emitted_keys:
        common.append(f"--num_workers={num_workers}")
    if "--steps" not in emitted_keys:
        common.append(f"--steps={steps}")
    if "--save_freq" not in emitted_keys:
        common.append(f"--save_freq={max(1, min(steps, save_freq))}")

    if parent_ckpt is not None:
        head = [f"--policy.path={parent_ckpt}"]
        if model_type in ("act", "turbovla"):
            head.append("--policy.device=cuda")
    elif model_type == "act":
        head = ["--policy.type=act", "--policy.device=cuda"]
    elif model_type == "smolvla":
        if smolvla_base is None:
            raise ValueError("thiếu base SmolVLA (ensure_smolvla_base)")
        head = [f"--policy.path={smolvla_base}"]
    elif model_type == "turbovla":
        weights_dir = Path(os.environ.get("STUDIO_TURBOVLA_WEIGHTS") or (root / "models" / "turbovla"))
        head = ["--policy.device=cuda", f"--policy.weights_dir={weights_dir}"]
    else:
        head = [f"--policy.type={model_type}", "--policy.device=cuda"]

    if lr is not None and "--policy.optimizer_lr" not in emitted_keys:
        common.append(f"--policy.optimizer_lr={float(lr):g}")
    if isinstance(episodes, list) and episodes:
        common.append(f"--dataset.episodes=[{','.join(map(str, episodes))}]")

    phase_plan = job.get("phase_plan")
    if model_type == "turbovla":
        tv_py = os.environ.get("STUDIO_TURBOVLA_PYTHON") or sys.executable
        tv_script = Path(
            os.environ.get("STUDIO_TURBOVLA_SCRIPT")
            or (Path(__file__).resolve().parents[1] / "apps/Training-Management-Server/scripts/turbovla_policy.py")
        )
        extra_phase = []
        if isinstance(phase_plan, dict):
            plan_file = root / f"{run_name}.phase_plan.json"
            plan_file.write_text(json.dumps(phase_plan), encoding="utf-8")
            extra_phase.append(f"--phase-plan={plan_file}")
        cmd = [tv_py, "-u", str(tv_script), "train", *head, *cli_args, *common, *extra_phase]
    elif isinstance(phase_plan, dict) and phase_train_script and phase_train_script.is_file():
        plan_file = root / f"{run_name}.phase_plan.json"
        plan_file.write_text(json.dumps(phase_plan), encoding="utf-8")
        cmd = [sys.executable, "-u", str(phase_train_script), f"--phase-plan={plan_file}", *head, *cli_args, *common]
    else:
        try:
            has_new = importlib.util.find_spec("lerobot.scripts.lerobot_train") is not None
        except ModuleNotFoundError:  # chưa cài lerobot ở máy này: dùng tên module mới
            has_new = True
        mod = "lerobot.scripts.lerobot_train" if has_new else "lerobot.scripts.train"
        cmd = [sys.executable, "-u", "-m", mod, *head, *cli_args, *common]

    return cmd, out_dir


def run_job(
    base_url: str,
    token: str,
    root: Path,
    job: dict[str, Any],
    phase_train_script: Path | None,
    num_workers: int,
    hf_org: str | None,
) -> None:
    jid = int(job["id"])
    params = job["params"]
    run_name = str(params["run"])
    dataset_id = str(params["dataset"])
    init_model = params.get("init_model")

    t0 = time.time()
    train_root = None
    try:
        ds_dir = ensure_dataset(base_url, token, root, dataset_id, jid)
        if job.get("train_stats"):  # train trên một phần episode: stats chuẩn hóa chỉ từ các episode đó
            train_root = make_train_root(ds_dir, job["train_stats"], root / "train_roots" / run_name)
            ds_dir = train_root
            post_log(base_url, token, jid, "[colab] Stats chuẩn hóa: chỉ từ các episode train")
        parent_ckpt = (
            ensure_parent_checkpoint(base_url, token, root, str(init_model), jid) if init_model else None
        )
        smolvla_base = (
            ensure_smolvla_base(base_url, token, root, params.get("init"), jid)
            if parent_ckpt is None and str(params.get("model", "act")).lower() == "smolvla"
            else None
        )
        cmd, out_dir = build_train_command(
            job, root, ds_dir, parent_ckpt, phase_train_script, num_workers, smolvla_base
        )
        post_log(base_url, token, jid, f"[colab] Start train: {' '.join(cmd)}")

        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        assert proc.stdout is not None
        buf: list[str] = []
        last_flush = time.time()
        for line in proc.stdout:
            sys.stdout.write(line)
            buf.append(line.rstrip("\n"))
            if len(buf) >= 20 or (time.time() - last_flush) >= 5:
                post_log(base_url, token, jid, "\n".join(buf))
                buf.clear()
                last_flush = time.time()
        code = proc.wait()
        if buf:
            post_log(base_url, token, jid, "\n".join(buf))

        seconds = time.time() - t0
        if code != 0:
            api_json(
                base_url,
                token,
                "POST",
                f"/api/colab/jobs/{jid}/finish",
                {"status": "failed", "exit_code": code, "seconds": seconds, "error": f"Colab exit code {code}"},
            )
            return

        hf_repo_id = None
        if hf_org:
            try:
                from huggingface_hub import HfApi

                hf_repo_id = f"{hf_org}/{run_name}"
                post_log(base_url, token, jid, f"[colab] Backup lên Hugging Face: {hf_repo_id}...")
                hf = HfApi()
                hf.create_repo(hf_repo_id, repo_type="model", exist_ok=True)
                hf.upload_folder(folder_path=str(out_dir), repo_id=hf_repo_id, repo_type="model")
            except Exception as exc:
                post_log(base_url, token, jid, f"[colab] HF backup warning: {exc}")
                hf_repo_id = None

        upload_outputs(base_url, token, jid, run_name, out_dir)

        api_json(
            base_url,
            token,
            "POST",
            f"/api/colab/jobs/{jid}/finish",
            {"status": "succeeded", "exit_code": 0, "seconds": seconds, "hf_repo_id": hf_repo_id},
        )
        print(f"[colab-worker] Job #{jid} ({run_name}) completed in {seconds/60:.1f} min.", flush=True)
    except Exception as exc:
        seconds = time.time() - t0
        post_log(base_url, token, jid, f"[colab] Lỗi: {exc}")
        try:
            api_json(
                base_url,
                token,
                "POST",
                f"/api/colab/jobs/{jid}/finish",
                {"status": "failed", "exit_code": 1, "seconds": seconds, "error": str(exc)},
            )
        except Exception as finish_exc:
            print(f"[colab-worker] Failed to report error for #{jid}: {finish_exc}", flush=True)
    finally:
        for candidate in (train_root, root / "train_roots" / f"{run_name}_groot"):
            if candidate is not None and candidate.exists():
                try:
                    remove_train_root(candidate)
                except OSError as exc:
                    print(f"[colab-worker] Không xóa được {candidate}: {exc}", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser(description="P-005 Google Colab Remote Training Worker")
    ap.add_argument("--url", default=os.environ.get("STUDIO_URL", ""), help="Cloudflare Tunnel URL của backend")
    ap.add_argument("--token", default=os.environ.get("STUDIO_COLAB_TOKEN", ""), help="Token bảo vệ /api/colab")
    ap.add_argument("--data-root", default=os.environ.get("COLAB_DATA_ROOT", "/content/grasp-data"))
    ap.add_argument("--phase-script", default="", help="Đường dẫn tới scripts/phase_train.py nếu có")
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--poll-seconds", type=int, default=10)
    ap.add_argument("--hf-org", default=os.environ.get("HF_ORG", ""), help="Tùy chọn: org HF để backup model")
    ap.add_argument("--upload-only", type=int, default=0, metavar="JOB_ID",
                    help="Không train: gửi lại outputs/<--run> đã train xong của job này rồi báo xong (vd sau lỗi 413)")
    ap.add_argument("--run", default="", help="Tên run (thư mục outputs/<run>) cho --upload-only")
    ap.add_argument("--seconds", type=float, default=0.0, help="Thời gian train (giây) ghi vào tóm tắt, cho --upload-only")
    args = ap.parse_args()

    if not args.url or not args.token:
        print("Cần truyền --url (hoặc STUDIO_URL) và --token (hoặc STUDIO_COLAB_TOKEN).", file=sys.stderr)
        return 2

    root = Path(args.data_root)
    root.mkdir(parents=True, exist_ok=True)
    if args.upload_only:
        if not args.run:
            print("--upload-only cần --run <tên run>", file=sys.stderr)
            return 2
        jid = args.upload_only
        upload_outputs(args.url, args.token, jid, args.run, root / "outputs" / args.run)
        api_json(args.url, args.token, "POST", f"/api/colab/jobs/{jid}/finish",
                 {"status": "succeeded", "exit_code": 0, "seconds": args.seconds})  # luôn có số: None thì server không ghi tóm tắt, không xếp validate
        print(f"[colab-worker] Đã gửi lại outputs/{args.run} cho job #{jid}.", flush=True)
        return 0
    phase_script = Path(args.phase_script) if args.phase_script else None

    print(f"[colab-worker] Connected to {args.url} | data_root={root}", flush=True)
    while True:
        try:
            res = api_json(args.url, args.token, "POST", "/api/colab/jobs/claim", {})
            job = res.get("job")
            if job:
                print(f"[colab-worker] Claimed job #{job['id']}: {job['name']}", flush=True)
                run_job(args.url, args.token, root, job, phase_script, args.num_workers, args.hf_org or None)
                continue
        except urllib.error.HTTPError as exc:
            print(f"[colab-worker] HTTP {exc.code}: {exc.read().decode(errors='replace')}", flush=True)
        except Exception as exc:
            print(f"[colab-worker] Poll error: {exc}", flush=True)
        time.sleep(args.poll_seconds)


if __name__ == "__main__":
    raise SystemExit(main())

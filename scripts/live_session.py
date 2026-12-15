"""Job `live_session` trên GPU runner (ADR-028): checkpoint đã duyệt chạy trên Jetson nối sim, giữ tunnel ra backend.

Các bước (mỗi bước báo `phase` lên trang chạy thử):
1. Bundle trên Jetson: dùng lại bundle đã deploy của checkpoint (`~/robot-agent-monitor/models/<profile>/<version>`, do
   bước Jetson trước để lại); chưa có thì tải checkpoint từ Hugging Face ở commit đã ghim, xuất bundle, deploy (namespace
   sim, như gate2; TensorRT warmup có thể mất vài phút).
2. Mở phiên sim của Đạt (`shelf_task_session.py --headless --executor policy --agent-url …`), chờ API 127.0.0.1 sẵn sàng.
3. Mở WebSocket `<server>/api/live/<job>/tunnel` (token runner ở biến môi trường `RUNNER_TOKEN`, không nằm trong argv):
   chuyển tiếp yêu cầu tới API của phiên, đẩy ảnh camera (~10 hình/giây mỗi camera), dừng khi backend báo `stop`, hết
   `--max-minutes`, hoặc phiên sim thoát. Mất kết nối thì nối lại.

Cấu hình `[live]` trong config.toml của runner (gpu_runner.py truyền vào): isaac_python, session_script, sim_scripts,
train_python, turbovla_python, agent_url, embodiment, ros_distro, http_port.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

CAMERA_BYTES = {"front": b"F", "wrist": b"W"}
FPS = 10.0
READY_TIMEOUT_S = 600


def log(msg: str) -> None:
    print(f"[live] {msg}", flush=True)


class Tunnel:
    """Một kết nối WebSocket tới backend; gửi thread-safe."""

    def __init__(self, url: str, token: str):
        from websockets.sync.client import connect  # noqa: PLC0415

        self.ws = connect(url, additional_headers={"Authorization": f"Bearer {token}"}, max_size=8 * 2**20,
                          open_timeout=20, ping_interval=20)
        self.lock = threading.Lock()
        self.closed = False

    def send(self, data: str | bytes) -> None:
        with self.lock:
            self.ws.send(data)

    def phase(self, text: str) -> None:
        log(text)
        try:
            self.send(json.dumps({"type": "phase", "text": text}, ensure_ascii=False))
        except Exception:
            pass


def http(port: int, method: str, path: str, query: str = "", body=None, timeout: float = 25.0) -> tuple[int, object]:
    url = f"http://127.0.0.1:{port}{path}" + (f"?{query}" if query else "")
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(url, data=data, method=method, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            raw = r.read()
            code = r.status
    except urllib.error.HTTPError as e:
        raw, code = e.read(), e.code
    except OSError as e:
        return 502, {"detail": f"phiên sim không trả lời: {e}"}
    try:
        return code, json.loads(raw or b"null")
    except ValueError:
        return code, {"text": raw.decode("utf-8", "replace")[:2000]}


def ssh_base(jetson: str, key: str | None) -> list[str]:
    cmd = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=8"]
    return [*cmd, *(["-i", str(Path(key).expanduser())] if key else []), jetson]


def deployed_version(jetson: str, key: str | None, profile: str, wanted: str | None) -> str | None:
    """Phiên bản bundle của profile đã có trên Jetson: đúng `wanted` nếu có, không thì bản mới nhất."""
    p = subprocess.run([*ssh_base(jetson, key), f"ls -1 ~/robot-agent-monitor/models/{shlex.quote(profile)} 2>/dev/null"],
                       capture_output=True, text=True, timeout=30)
    versions = sorted(v.strip() for v in p.stdout.splitlines() if v.strip() and not v.startswith("."))
    if wanted and wanted in versions:
        return wanted
    return versions[-1] if versions else None


def export_and_deploy(a, cfg: dict, tunnel: Tunnel, profile: str) -> str:
    from huggingface_hub import snapshot_download  # noqa: PLC0415

    version = time.strftime("live-%Y%m%d-%H%M%S")
    work = Path(a.work_dir) / f"live_{a.job_id}"
    work.mkdir(parents=True, exist_ok=True)
    tunnel.phase("Tải checkpoint từ Hugging Face")
    ck = Path(snapshot_download(a.hf_repo, revision=a.hf_commit, local_dir=work / "ckpt",
                                token=os.environ.get("HF_TOKEN") or None))
    ck = next((p.parent for p in ck.rglob("config.json") if p.parent.name == "pretrained_model" or p.parent == ck), ck)
    scripts = Path(cfg["sim_scripts"])
    bundle = work / f"{profile}_{version}.zip"
    tunnel.phase("Xuất bundle cho Jetson")
    if a.family == "turbovla":
        cmd = [cfg.get("turbovla_python") or cfg["train_python"], "-u", str(scripts / "export_turbovla_bundle.py"),
               "--checkpoint", str(ck), "--robot-id", a.robot_id, "--embodiment", cfg["embodiment"]]
    else:
        cmd = [cfg["train_python"], "-u", str(scripts / "export_bundle.py"), "--checkpoint", str(ck), "--family",
               a.family, "--robot-id", a.robot_id, "--sim-namespace", "franka_sim"]
    cmd += ["--id", profile, "--version", version, "--out", str(bundle), "--exec-steps", str(a.exec_steps)]
    subprocess.run(cmd, check=True, cwd=str(scripts.parent))
    tunnel.phase("Deploy lên Jetson (có thể mất vài phút để TensorRT khởi động)")
    user, _, host = a.jetson.rpartition("@")
    dep = [cfg["train_python"], "-u", str(scripts / "deploy_jetson.py"), "--bundle", str(bundle), "--host", host,
           "--user", user or "jetson", "--force"] + (["--identity-file", a.jetson_key] if a.jetson_key else [])
    subprocess.run(dep, check=True, cwd=str(scripts.parent))
    return version


def start_session(a, cfg: dict, profile: str, version: str) -> subprocess.Popen:
    isaac = Path(cfg["isaac_python"])
    distro = cfg.get("ros_distro") or "jazzy"  # như bước Jetson (STUDIO_ROS_DISTRO); rclpy humble thiếu Subscription.get_publisher_count
    env = dict(os.environ, PYTHONNOUSERSITE="1", ROS_DISTRO=distro, ROS_DOMAIN_ID="0", ROS_LOCALHOST_ONLY="0",
               ROS_AUTOMATIC_DISCOVERY_RANGE="SUBNET", RMW_IMPLEMENTATION="rmw_fastrtps_cpp",
               SHELF_SIM_SCRIPTS=str(cfg["sim_scripts"]))
    ros = isaac.parent / "exts" / "isaacsim.ros2.core" / distro
    env["PATH"] = str(ros / "lib") + os.pathsep + env.get("PATH", "")
    env["PYTHONPATH"] = str(ros / "rclpy") + os.pathsep + env.get("PYTHONPATH", "")
    cmd = [str(isaac), str(cfg["session_script"]), "--headless", "--http-port", str(a.port), "--executor", "policy",
           "--agent-url", cfg["agent_url"], "--agent-profile", profile, "--agent-version", version]
    log("mở phiên sim: " + " ".join(shlex.quote(c) for c in cmd))
    return subprocess.Popen(cmd, env=env, cwd=str(Path(cfg["session_script"]).parent))


def wait_ready(a, proc: subprocess.Popen) -> None:
    t0 = time.monotonic()
    while time.monotonic() - t0 < READY_TIMEOUT_S:
        if proc.poll() is not None:
            raise RuntimeError(f"phiên sim thoát sớm (mã {proc.returncode})")
        code, _ = http(a.port, "GET", "/api/state", timeout=5)
        if code == 200:
            return
        time.sleep(3)
    raise RuntimeError("phiên sim chưa sẵn sàng sau 10 phút")


def pump_cameras(a, tunnel: Tunnel, stop: threading.Event) -> None:
    gap = 1.0 / FPS
    while not stop.is_set() and not tunnel.closed:
        t0 = time.monotonic()
        for cam, tag in CAMERA_BYTES.items():
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{a.port}/api/camera/{cam}.jpg", timeout=3) as r:
                    img = r.read()
                if img:
                    tunnel.send(tag + img)
            except Exception:
                pass
        stop.wait(max(0.0, gap - (time.monotonic() - t0)))


def serve(a, tunnel: Tunnel, proc: subprocess.Popen, deadline: float) -> str:
    """Trả lý do dừng: "stop" (backend), "time", "session", "disconnect"."""
    stop = threading.Event()
    cams = threading.Thread(target=pump_cameras, args=(a, tunnel, stop), daemon=True)
    cams.start()
    tunnel.send(json.dumps({"type": "ready"}))

    def handle(m: dict) -> None:
        code, body = http(a.port, str(m.get("method") or "GET"), str(m.get("path") or "/api/state"),
                          str(m.get("query") or ""), m.get("body"))
        try:
            tunnel.send(json.dumps({"type": "res", "id": m.get("id"), "status": code, "body": body}, ensure_ascii=False))
        except Exception:
            pass

    try:
        while True:
            if proc.poll() is not None:
                return "session"
            if time.monotonic() > deadline:
                return "time"
            try:
                raw = tunnel.ws.recv(timeout=1.0)
            except TimeoutError:
                continue
            except Exception:
                return "disconnect"
            if isinstance(raw, bytes):
                continue
            m = json.loads(raw)
            if m.get("type") == "stop":
                return "stop"
            if m.get("type") == "req":  # /api/events chờ tới 20 s: mỗi yêu cầu một luồng
                threading.Thread(target=handle, args=(m,), daemon=True).start()
    finally:
        stop.set()
        tunnel.closed = True


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--server", required=True)
    ap.add_argument("--job-id", type=int, required=True)
    ap.add_argument("--config-json", required=True, help="mục [live] của config.toml, dạng JSON")
    ap.add_argument("--hf-repo", required=True)
    ap.add_argument("--hf-commit", required=True)
    ap.add_argument("--model-id", required=True)
    ap.add_argument("--family", required=True)
    ap.add_argument("--robot-id", default="franka_fr3")
    ap.add_argument("--profile", required=True, help="id bundle trên Robot Agent")
    ap.add_argument("--bundle-version", default="", help="phiên bản đã deploy ở bước Jetson, nếu biết")
    ap.add_argument("--jetson", required=True, help="user@host của Jetson (SSH)")
    ap.add_argument("--jetson-key", default="")
    ap.add_argument("--max-minutes", type=float, default=20)
    ap.add_argument("--exec-steps", type=int, default=10)
    ap.add_argument("--work-dir", default=".")
    a = ap.parse_args()
    cfg = json.loads(a.config_json)
    a.port = int(cfg.get("http_port") or 8765)
    token = os.environ.get("RUNNER_TOKEN") or ""
    if not token:
        raise SystemExit("thiếu RUNNER_TOKEN")
    ws_url = re.sub(r"^http", "ws", a.server.rstrip("/")) + f"/api/live/{a.job_id}/tunnel"
    deadline = time.monotonic() + a.max_minutes * 60
    tunnel = Tunnel(ws_url, token)
    proc = None
    try:
        tunnel.phase("Kiểm bundle trên Jetson")
        version = deployed_version(a.jetson, a.jetson_key or None, a.profile, a.bundle_version or None)
        if version is None:
            version = export_and_deploy(a, cfg, tunnel, a.profile)
        else:
            log(f"dùng lại bundle {a.profile}/{version} trên Jetson")
        tunnel.phase("Mở Isaac Sim, model chạy trên Jetson")
        proc = start_session(a, cfg, a.profile, version)
        wait_ready(a, proc)
        log("phiên sẵn sàng")
        while True:
            why = serve(a, tunnel, proc, deadline)
            log(f"dừng phục vụ: {why}")
            if why != "disconnect":
                break
            time.sleep(3)  # backend khởi động lại / mạng chập chờn: nối lại, phiên sim vẫn giữ
            tunnel = Tunnel(ws_url, token)
    finally:
        if proc is not None and proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=20)
            except subprocess.TimeoutExpired:
                proc.kill()
        try:
            tunnel.ws.close()
        except Exception:
            pass


if __name__ == "__main__":
    try:
        main()
    except subprocess.CalledProcessError as exc:
        print(f"[live] lỗi ở bước: {' '.join(map(str, exc.cmd[:3]))} … (mã {exc.returncode})", file=sys.stderr)
        sys.exit(1)

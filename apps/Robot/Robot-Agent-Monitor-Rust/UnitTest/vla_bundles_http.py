"""HTTP smoke test for /api/vla/bundles (model management) against a built agent.

    python UnitTest/vla_bundles_http.py --executable target/debug/robot-agent

Starts the agent on a temporary SQLite database and models directory, then uploads,
edits, disables and deletes a bundle, checks the error cases and the startup scan of
bundles copied to disk. The ONNX file is placeholder bytes: without the `onnx` feature
an enabled bundle reports `failed` ("no ONNX support"), which is the expected status.
"""
import argparse
import hashlib
import io
import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
import uuid
import zipfile
from pathlib import Path

ROBOT = "fixture_robot"
TOKEN = "test-token-0123456789"


def bundle(version="v1", corrupt=False):
    onnx = b"placeholder onnx graph " + version.encode()
    manifest = {
        "schema": 3, "control_hz": 25, "id": "fixture", "version": version, "family": "act", "robot_id": ROBOT,
        "uses_task": False, "state_dim": 1, "action_dim": 1, "chunk_size": 2, "exec_steps": 2, "denoise_steps": 0,
        "cameras": [], "joint_map": {"state": ["source"], "action": ["target"]},
        "normalization": {"state": {"mean": [1], "std": [2]}, "action": {"mean": [0], "std": [1]}},
        "joint_limits": {"target": [-0.08, 0.08]}, "joint_velocity_limits": {"target": 1},
        "graphs": {"main": {"file": "policy.onnx", "inputs": {"state": "state"}, "outputs": {"actions": "actions"}}},
        "sha256": {"policy.onnx": hashlib.sha256(b"x" if corrupt else onnx).hexdigest()},
    }
    return {"manifest.json": json.dumps(manifest).encode(), "policy.onnx": onnx}


def multipart(files, fields=None, part="files"):
    boundary = uuid.uuid4().hex
    out = bytearray()
    for name, value in (fields or {}).items():
        out += f'--{boundary}\r\nContent-Disposition: form-data; name="{name}"\r\n\r\n{value}\r\n'.encode()
    for name, data in files.items():
        out += (f'--{boundary}\r\nContent-Disposition: form-data; name="{part}"; filename="{name}"\r\n'
                "Content-Type: application/octet-stream\r\n\r\n").encode() + data + b"\r\n"
    out += f"--{boundary}--\r\n".encode()
    return bytes(out), f"multipart/form-data; boundary={boundary}"


class Agent:
    def __init__(self, executable, root, token=None, max_bundle_bytes=None):
        self.port = free_port()
        env = dict(os.environ, AGENT_LISTEN=f"127.0.0.1:{self.port}", ROBOT_AGENT_DATABASE=str(root / "agent.db"),
                   URDF_DATA_ROOT=str(root / "urdf"), VLA_MODELS_DIR=str(root / "models"), VLA_ROBOT_ID=ROBOT,
                   ROS_ENABLED="false")
        env.pop("VLA_MODEL_TOKEN", None)
        env.pop("VLA_BUNDLE_MAX_BYTES", None)
        if token:
            env["VLA_MODEL_TOKEN"] = token
        if max_bundle_bytes is not None:
            env["VLA_BUNDLE_MAX_BYTES"] = str(max_bundle_bytes)
        self.log = open(root / f"agent-{self.port}.log", "wb")
        self.process = subprocess.Popen([executable], env=env, stdout=self.log, stderr=subprocess.STDOUT)
        deadline = time.time() + 30
        while time.time() < deadline:
            try:
                self.call("GET", "/api/vla/target")
                return
            except OSError:
                if self.process.poll() is not None:
                    break
                time.sleep(0.2)
        self.stop()
        raise SystemExit(f"Agent did not start; see {self.log.name}")

    def call(self, method, path, body=None, content_type="application/json", headers=None):
        data = json.dumps(body).encode() if isinstance(body, (dict, list)) else body
        request = urllib.request.Request(f"http://127.0.0.1:{self.port}{path}", data=data, method=method,
                                         headers={**({"Content-Type": content_type} if data else {}), **(headers or {})})
        try:
            with urllib.request.urlopen(request, timeout=30) as response:
                return response.status, parse(response.read())
        except urllib.error.HTTPError as error:
            return error.code, parse(error.read())

    def upload(self, files, fields=None, headers=None, part="files"):
        body, content_type = multipart(files, fields, part)
        return self.call("POST", "/api/vla/bundles", body, content_type, headers)

    def stop(self):
        self.process.terminate()
        try:
            self.process.wait(10)
        except subprocess.TimeoutExpired:
            self.process.kill()
        self.log.close()


def parse(raw):
    try:
        return json.loads(raw or b"null")
    except ValueError:
        return {"message": raw.decode(errors="replace")}


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def expect(condition, message):
    if not condition:
        raise AssertionError(message)
    print(f"ok  {message}")


def archive(files):
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_DEFLATED) as zipped:
        for name, data in files.items():
            with zipped.open(name, "w", force_zip64=True) as entry:
                entry.write(data)
    return {"bundle.zip": buffer.getvalue()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--executable", required=True)
    args = parser.parse_args()
    executable = str(Path(args.executable).resolve())
    root = Path(tempfile.mkdtemp(prefix="vla-bundles-"))
    (root / "agent.db").touch()
    try:
        agent = Agent(executable, root)
        try:
            status, target = agent.call("GET", "/api/vla/target")
            expect(status == 200 and target["robotId"] == ROBOT and target["bundleMaxBytes"] >= 10 * 1024**3
                   and "modelTokenRequired" not in target, "target reports robot and upload limit")
            expect(agent.call("GET", "/api/vla/bundles") == (200, []), "empty model list")

            status, model = agent.upload(bundle(), {"displayName": "Fixture pick", "notes": "first"})
            expect(status == 201 and model["key"] == "fixture@v1" and model["source"] == "upload"
                   and model["displayName"] == "Fixture pick" and model["isEnabled"] is True
                   and model["trainingSteps"] is None
                   and model["status"] in ("loading", "ready", "failed"), f"upload installs bundle ({model['status']})")
            expect((root / "models/fixture/v1/policy.onnx").is_file(), "files moved to {id}/{version}")

            status, body = agent.upload(bundle())
            expect(status == 409, f"same version is a conflict: {body['message']}")
            status, body = agent.upload(bundle("v2", corrupt=True))
            expect(status == 400 and "SHA-256" in body["message"], f"bad digest rejected: {body['message']}")
            status, body = agent.upload({"../manifest.json": b"{}"})
            expect(status == 400, f"path in file name rejected: {body['message']}")
            status, body = agent.upload({**bundle("v3"), "extra.bin": b"x"})
            expect(status == 400 and "not listed" in body["message"], f"unlisted file rejected: {body['message']}")
            status, _ = agent.upload(bundle("v4"), headers={"Origin": "http://evil.example"})
            expect(status == 403, "foreign Origin rejected")
            expect(not [p for p in (root / "models").iterdir() if p.name.startswith(".upload-")],
                   "failed uploads leave no staging directories")

            mid = model["id"]
            status, off = agent.call("PUT", f"/api/vla/bundles/{mid}", {"isEnabled": False, "displayName": "Renamed"})
            expect(status == 200 and off["status"] == "disabled" and off["displayName"] == "Renamed",
                   "disable and rename")
            status, _ = agent.call("PUT", f"/api/vla/bundles/{mid}", {"unknown": 1})
            expect(status == 400, "unknown update field rejected")
            expect(agent.call("GET", "/api/vla/models") == (200, []), "disabled model is not offered for commands")
            status, body = agent.call("DELETE", f"/api/vla/bundles/{mid}")
            expect(status == 200 and body["deleted"] is True, "delete model")
            expect(not (root / "models/fixture").exists(), "delete removes files")
            expect(agent.call("GET", f"/api/vla/bundles/{mid}")[0] == 404, "deleted model is gone")
            files = bundle("zip1")
            files["manifest.json"] = json.dumps(
                {**json.loads(files["manifest.json"]), "training_steps": 7500}
            ).encode()
            status, zipped = agent.upload(archive(files), {"isEnabled": "false"}, part="archive")
            expect(status == 201 and zipped["trainingSteps"] == 7500 and zipped["status"] == "disabled",
                   f"ZIP64 installs and reports training steps: {zipped}")
            expect(agent.call("GET", "/api/vla/bundles")[1][0]["trainingSteps"] == 7500,
                   "model list reads checkpoint step from disk")
            expect(agent.call("DELETE", f"/api/vla/bundles/{zipped['id']}")[0] == 200, "delete ZIP bundle")
            status, _ = agent.upload(archive({"../manifest.json": b"{}"}), part="archive")
            expect(status == 400, "ZIP traversal rejected")
            expect(not list((root / "models").glob(".upload-*")), "ZIP upload leaves no staging files")
        finally:
            agent.stop()

        agent = Agent(executable, root, max_bundle_bytes=2048)
        try:
            status, _ = agent.upload({"bundle.zip": b"x" * 2049}, part="archive")
            expect(status == 413, "ZIP upload size limit enforced")
            compressed = archive({**bundle("oversize"), "extra.bin": b"x" * 2049})
            expect(len(compressed["bundle.zip"]) < 2048, "compressed fixture fits upload limit")
            status, _ = agent.upload(compressed, part="archive")
            expect(status == 413, "ZIP expanded size limit enforced")
            expect(not list((root / "models").glob(".upload-*")), "oversized ZIP leaves no staging files")
        finally:
            agent.stop()

        # Bundles copied to disk (old SSH deploys) are recorded at startup; newest enabled.
        for version in ("2026-01-01-r01", "2026-02-01-r01"):
            folder = root / "models/fixture" / version
            folder.mkdir(parents=True)
            for name, data in bundle(version).items():
                (folder / name).write_bytes(data)
        agent = Agent(executable, root, token=TOKEN)
        try:
            status, models = agent.call("GET", "/api/vla/bundles")
            expect(status == 200 and [(m["version"], m["isEnabled"], m["source"]) for m in models]
                   == [("2026-01-01-r01", False, "disk"), ("2026-02-01-r01", True, "disk")],
                   "startup scan records disk bundles")
            status, _ = agent.upload(bundle("v5"))
            expect(status == 201, "a leftover VLA_MODEL_TOKEN no longer blocks uploads")
        finally:
            agent.stop()
        print("All VLA bundle HTTP checks passed")
    finally:
        shutil.rmtree(root, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())

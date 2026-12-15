"""Tests for backend/app/devices.py against a stub robot agent.

    cd apps/Training-Management-Server && python -m unittest scripts.test_devices   (or run this file directly)
"""
import hashlib
import io
import json
import os
import sys
import tempfile
import threading
import unittest
import zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TMP = tempfile.mkdtemp(prefix="studio-devices-")
os.environ.update(STUDIO_ENV_FILE=str(Path(TMP) / "none.env"), STUDIO_DB=str(Path(TMP) / "studio.db"),
                  STUDIO_BUNDLES_DIR=str(Path(TMP) / "bundles"))
sys.path.insert(0, str(ROOT / "backend"))
from app import db, devices  # noqa: E402

TOKEN = "stub-token-0123456789"


def make_bundle(path, version="v1", robot="fixture_robot", size=3 * 1024 * 1024):
    onnx = os.urandom(size)
    manifest = {"schema": 3, "control_hz": 25, "id": "arm", "version": version, "family": "act", "robot_id": robot,
                "sha256": {"policy.onnx": hashlib.sha256(onnx).hexdigest()}}
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("policy.onnx", onnx)
        z.writestr("manifest.json", json.dumps(manifest))
    return manifest


class Stub(BaseHTTPRequestHandler):
    received = []
    require_token = True

    def log_message(self, *args):
        pass

    def _send(self, status, body):
        data = json.dumps(body).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _auth(self):
        return not self.require_token or self.headers.get("Authorization") == f"Bearer {TOKEN}"

    def do_GET(self):
        if self.path == "/api/vla/target":
            return self._send(200, {"robotId": "fixture_robot", "bundleMaxBytes": 10**9, "modelTokenRequired": True})
        self._send(200, [])

    def do_PUT(self):
        self.rfile.read(int(self.headers.get("Content-Length", 0)))
        self._send(401, {"message": "A valid model management token is required"}) if not self._auth() else self._send(404, {"message": "VLA model not found"})

    def do_POST(self):
        length = int(self.headers["Content-Length"])
        body = self.rfile.read(length)
        if not self._auth():
            return self._send(401, {"message": "A valid model management token is required"})
        if self.path == "/api/vla/bundles":
            Stub.received.append((self.headers["Content-Type"], body))
            return self._send(201, {"id": 1, "key": "arm@v1", "status": "loading"})
        self._send(404, {"message": "no"})


class DeviceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        db.init()
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), Stub)
        threading.Thread(target=cls.server.serve_forever, daemon=True).start()
        cls.url = f"http://127.0.0.1:{cls.server.server_port}"
        devices.C.BUNDLES.mkdir(parents=True, exist_ok=True)

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()

    def setUp(self):
        Stub.received.clear()
        with db.session() as con:
            con.execute("DELETE FROM device")
        for p in devices.C.BUNDLES.glob("*"):
            p.unlink()

    def device(self, token=TOKEN):
        devices.delete_device("jetson")
        did = devices.create_device({"id": "jetson", "name": "Jetson", "url": self.url + "/", "token": token})
        return devices.get_device(did)

    def test_device_records_hide_token_and_validate(self):
        self.device()
        [row] = devices.list_devices()
        self.assertEqual((row["url"], row["has_token"]), (self.url, True))
        self.assertNotIn("token", row)
        with self.assertRaises(devices.Conflict):
            devices.create_device({"id": "jetson", "name": "x", "url": self.url})
        for bad in ("ftp://host", "http://user:pw@host", "host", "http://h/?q=1"):
            with self.assertRaises(devices.Invalid):
                devices.create_device({"id": "other", "name": "x", "url": bad})
        devices.update_device("jetson", {"name": "Renamed"})
        self.assertTrue(devices.get_device("jetson")["token"])         # omitted token is kept
        devices.update_device("jetson", {"token": ""})
        self.assertFalse(devices.get_device("jetson")["token"])        # empty clears it
        self.assertTrue(devices.delete_device("jetson"))

    def test_status_reports_offline_without_raising(self):
        self.assertTrue(devices.status(self.device())["online"])
        down = devices.get_device(devices.create_device({"id": "gone", "name": "g", "url": "http://127.0.0.1:9"}))
        result = devices.status(down)
        self.assertFalse(result["online"])
        self.assertIn("không kết nối", result["error"])

    def test_deploy_streams_every_file_with_a_correct_length(self):
        path = devices.C.BUNDLES / "arm-v1.zip"
        manifest = make_bundle(path)
        report = {"status": "passed", "bundle_sha256": devices.sha256_file(path), **{k: manifest[k] for k in ("id", "version", "robot_id")}}
        (devices.C.BUNDLES / "arm-v1.gate.json").write_text(json.dumps(report))
        listed = devices.list_bundles()
        self.assertEqual((listed[0]["valid"], listed[0]["gate"]), (True, "passed"))

        result = devices.deploy(self.device(), "arm-v1.zip", display_name="Pick", notes="n")
        self.assertEqual(result["key"], "arm@v1")
        [(content_type, body)] = Stub.received
        boundary = content_type.split("boundary=")[1]
        parts = {}
        for part in body.split(f"--{boundary}".encode())[1:-1]:
            head, _, data = part.partition(b"\r\n\r\n")
            parts[head.decode().split('name="')[1].split('"')[0] + ":" + (head.decode().split('filename="')[1].split('"')[0] if "filename" in head.decode() else "")] = data[:-2]
        self.assertEqual(parts["displayName:"], b"Pick")
        self.assertEqual(parts["isEnabled:"], b"true")
        with zipfile.ZipFile(path) as z:
            self.assertEqual(parts["files:policy.onnx"], z.read("policy.onnx"))
            self.assertEqual(parts["files:manifest.json"], z.read("manifest.json"))

    def test_deploy_requires_gate2_and_matching_robot_and_token(self):
        path = devices.C.BUNDLES / "arm-v1.zip"
        make_bundle(path, size=1024)
        with self.assertRaisesRegex(devices.Invalid, "Gate 2"):
            devices.deploy(self.device(), "arm-v1.zip")
        self.assertEqual(Stub.received, [])
        devices.deploy(self.device(), "arm-v1.zip", force=True)
        self.assertEqual(len(Stub.received), 1)

        make_bundle(devices.C.BUNDLES / "other.zip", robot="another_robot", size=1024)
        with self.assertRaisesRegex(devices.Invalid, "another_robot"):
            devices.deploy(self.device(), "other.zip", force=True)

        with self.assertRaises(devices.Remote) as ctx:
            devices.deploy(self.device(token="wrong-token-0000000"), "arm-v1.zip", force=True)
        self.assertEqual(ctx.exception.status, 401)

    def test_bundle_upload_validation_and_names(self):
        tmp, dest = devices.begin_bundle("good.zip")
        buffer = io.BytesIO()
        make_bundle(buffer, size=512)
        tmp.write_bytes(buffer.getvalue())
        self.assertEqual(devices.finish_bundle(tmp, dest), "good.zip")
        with self.assertRaises(devices.Conflict):
            devices.begin_bundle("good.zip")
        tmp, dest = devices.begin_bundle("bad.zip")
        tmp.write_bytes(b"not a zip")
        with self.assertRaises(devices.Invalid):
            devices.finish_bundle(tmp, dest)
        self.assertFalse(tmp.exists() or dest.exists())
        for name in ("../x.zip", "a/b.zip", "notzip.txt", ".hidden.zip"):
            with self.assertRaises(devices.Invalid):
                devices.begin_bundle(name)
        self.assertTrue(devices.delete_bundle("good.zip"))
        self.assertFalse(devices.delete_bundle("good.zip"))


if __name__ == "__main__":
    unittest.main()

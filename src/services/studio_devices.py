"""Robot devices and VLA bundle deployment over HTTP (replaces the SSH/scp scripts/deploy_jetson.py flow).

A *device* is one robot-agent (Robot-Agent-Monitor-Rust) reachable by URL. The studio stores its URL and an optional
management token (agent VLA_MODEL_TOKEN) in the `device` table, which is user data and survives reindex. The token is
never returned by the API. Bundles are ZIPs exported by scripts/export_bundle.py and live in STUDIO_BUNDLES_DIR;
deploying streams the ZIP's files to the agent's POST /api/vla/bundles, so nothing is buffered in memory.

Deployment requires a trusted export, Reviewer approval and Gate 2 evidence for the checkpoint or bundle."""

import hashlib
import http.client
import importlib.util
import json
import os
import re
import time
import uuid
from pathlib import Path
from urllib.parse import urlsplit
from zipfile import BadZipFile, ZipFile

from src.models.devices import DeviceConflictError, InvalidDeviceError, RemoteDeviceError
from src.services.studio_db import StudioPaths, one, rows

ID_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{1,40}$")
BUNDLE_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,100}\.zip$")
CHUNK = 1024 * 1024
TIMEOUT = 30  # seconds for a normal call
UPLOAD_TIMEOUT = 3600  # seconds of silence tolerated while the agent verifies a large bundle


def now():
    return time.strftime("%Y-%m-%dT%H:%M:%S")


# ---------------------------------------------------------------------------------------------- device records
def _clean_url(value):
    url = str(value or "").strip().rstrip("/")
    parts = urlsplit(url)
    if parts.scheme not in ("http", "https") or not parts.hostname or parts.username or parts.query or parts.fragment:
        raise InvalidDeviceError("url phải dạng http(s)://host[:port][/prefix], không kèm tài khoản hay query")
    return url


def _public(row):
    return {k: row[k] for k in ("id", "name", "url", "robot_id", "notes", "created", "updated")} | {
        "has_token": bool(row["token"])
    }


# ---------------------------------------------------------------------------------------------- calls to the agent
def _connect(device, timeout):
    parts = urlsplit(device["url"])
    cls = http.client.HTTPSConnection if parts.scheme == "https" else http.client.HTTPConnection
    return cls(parts.hostname, parts.port, timeout=timeout), parts.path.rstrip("/")


def _headers(device, extra=None):
    h = dict(extra or {})
    if device["token"]:
        h["Authorization"] = f"Bearer {device['token']}"
    return h


def _read(resp):
    raw = resp.read()
    try:
        body = json.loads(raw) if raw else None
    except ValueError:
        body = {"message": raw[:200].decode(errors="replace")}
    if resp.status >= 400:
        msg = body.get("message") if isinstance(body, dict) else None
        raise RemoteDeviceError(msg or f"robot trả lỗi HTTP {resp.status}", resp.status)
    return body


def call(device, method, path, body=None, timeout=TIMEOUT):
    conn, prefix = _connect(device, timeout)
    try:
        data = json.dumps(body).encode() if body is not None else None
        conn.request(
            method,
            prefix + path,
            body=data,
            headers=_headers(device, {"Content-Type": "application/json"} if data else None),
        )
        return _read(conn.getresponse())
    except (OSError, http.client.HTTPException) as e:
        raise RemoteDeviceError(f"không kết nối được robot ({device['url']}): {e}") from e
    finally:
        conn.close()


def status(device):
    """Reachability plus what the agent reports; never raises."""
    try:
        target = call(device, "GET", "/api/vla/target", timeout=5)
        return {"online": True, **target}
    except RemoteDeviceError as e:
        return {"online": False, "error": str(e)}


# ---------------------------------------------------------------------------------------------- bundles
def _deploy_module():
    spec = importlib.util.spec_from_file_location(
        "studio_deploy_jetson",
        Path(__file__).resolve().parents[2] / "apps/Training-Management-Server/scripts/deploy_jetson.py",
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_BUNDLE_CACHE: dict[tuple[str, int, int, int], tuple[dict, str]] = {}


def _inspect_bundle_cached(p):
    st = p.stat()
    key = (str(p), st.st_size, st.st_mtime_ns, st.st_ctime_ns)
    if key in _BUNDLE_CACHE:
        return _BUNDLE_CACHE[key]
    with p.open("rb") as file:
        manifest = _deploy_module().inspect_bundle(file)
        file.seek(0)
        digest = hashlib.file_digest(file, "sha256").hexdigest()
    _BUNDLE_CACHE[key] = manifest, digest
    return manifest, digest


def gate_state(path, manifest, digest):
    """'passed' when <bundle>.gate.json matches this exact bundle, 'mismatch' when it does not, else 'missing'."""
    report = path.with_name(path.name[:-4] + ".gate.json")
    if not report.is_file():
        return "missing"
    try:
        r = json.loads(report.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return "mismatch"
    ok = (
        isinstance(r, dict)
        and r.get("status") == "passed"
        and r.get("bundle_sha256") == digest
        and all(r.get(k) == manifest[k] for k in ("id", "version", "robot_id"))
    )
    return "passed" if ok else "mismatch"


def finish_bundle(tmp, dest):
    """Validate a fully written upload and move it into place; the partial file is always removed."""
    try:
        _deploy_module().inspect_bundle(tmp)
        try:
            os.link(tmp, dest)
        except FileExistsError as exc:
            raise DeviceConflictError(f"bundle {dest.name!r} already exists") from exc
    except (BadZipFile, ValueError, KeyError, TypeError) as e:
        raise InvalidDeviceError(f"bundle không hợp lệ: {e}") from e
    finally:
        tmp.unlink(missing_ok=True)
    return dest.name


class _MultipartBody:
    """Streams a multipart/form-data body made of text fields and ZIP members without loading them into memory."""

    def __init__(self, archive, names, fields):
        self.boundary = uuid.uuid4().hex
        self.archive, self.names, self.fields = archive, names, fields
        self.length = sum(len(h) + size + 2 for h, size, _ in self._parts()) + len(self._tail())

    def _tail(self):
        return f"--{self.boundary}--\r\n".encode()

    def _parts(self):
        for k, v in self.fields.items():
            h = f'--{self.boundary}\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n'.encode()
            data = str(v).encode()
            yield h, len(data), data
        for n in self.names:
            h = (
                f'--{self.boundary}\r\nContent-Disposition: form-data; name="files"; filename="{n}"\r\n'
                "Content-Type: application/octet-stream\r\n\r\n"
            ).encode()
            yield h, self.archive.getinfo(n).file_size, n

    def __iter__(self):
        for h, _, src in self._parts():
            yield h
            if isinstance(src, bytes):
                yield src
            else:
                with self.archive.open(src) as f:
                    while chunk := f.read(CHUNK):
                        yield chunk
            yield b"\r\n"
        yield self._tail()


class DeviceService:
    def __init__(self, paths: StudioPaths, reviews, gate2):
        self.paths = paths
        self.reviews = reviews
        self.gate2 = gate2

    @property
    def bundles(self):
        return self.paths.require_root() / "bundles"

    call = staticmethod(call)
    status = staticmethod(status)
    finish_bundle = staticmethod(finish_bundle)
    InvalidDeviceError = InvalidDeviceError
    DeviceConflictError = DeviceConflictError
    RemoteDeviceError = RemoteDeviceError

    def list_devices(self):
        with self.paths.session() as con:
            return [_public(r) for r in rows(con, "SELECT * FROM device ORDER BY name, id")]

    def get_device(self, did, con=None):
        if con is None:
            with self.paths.session() as c:
                return self.get_device(did, c)
        return one(con, "SELECT * FROM device WHERE id=?", (did,))

    def create_device(self, data):
        did = str(data.get("id") or "").strip()
        if not ID_RE.match(did):
            raise InvalidDeviceError("id gồm chữ thường/số/_/- (2–41 ký tự)")
        name = str(data.get("name") or "").strip()
        if not name:
            raise InvalidDeviceError("tên là bắt buộc")
        url = _clean_url(data.get("url"))
        with self.paths.session() as con:
            if self.get_device(did, con):
                raise DeviceConflictError(f"device '{did}' đã tồn tại")
            con.execute(
                "INSERT INTO device (id, name, url, robot_id, token, notes, created, updated) VALUES (?,?,?,?,?,?,?,?)",
                (
                    did,
                    name,
                    url,
                    (data.get("robot_id") or None),
                    (data.get("token") or None),
                    (data.get("notes") or None),
                    now(),
                    now(),
                ),
            )
        return did

    def update_device(self, did, patch):
        with self.paths.session() as con:
            row = self.get_device(did, con)
            if not row:
                return None
            vals = {}
            if "name" in patch:
                if not str(patch["name"] or "").strip():
                    raise InvalidDeviceError("tên là bắt buộc")
                vals["name"] = patch["name"].strip()
            if "url" in patch:
                vals["url"] = _clean_url(patch["url"])
            for k in ("robot_id", "notes"):
                if k in patch:
                    vals[k] = patch[k] or None
            if "token" in patch and patch["token"] is not None:  # omit/null keeps the token; "" clears it
                vals["token"] = patch["token"] or None
            if vals:
                cols = ", ".join(f"{k}=?" for k in vals)
                con.execute(f"UPDATE device SET {cols}, updated=? WHERE id=?", (*vals.values(), now(), did))
        return did

    def delete_device(self, did):
        with self.paths.session() as con:
            return con.execute("DELETE FROM device WHERE id=?", (did,)).rowcount > 0

    def bundle_path(self, name):
        if not BUNDLE_RE.match(name or ""):
            raise InvalidDeviceError("tên bundle phải là file .zip (chữ, số, _ - .)")
        return self.bundles / name

    _bundle_path = bundle_path

    def _deployment_checks(self, path, manifest, digest):
        # Only the exporter records this binding. Uploaded manifests are user input.
        with self.paths.session() as con:
            row = one(con, """
                SELECT json_extract(params, '$.model_id') AS model_id FROM job
                WHERE type='export_bundle' AND status='succeeded' AND json_extract(result, '$.sha256')=?
                ORDER BY id DESC LIMIT 1
            """, (digest,))
        if not row or not row["model_id"]:
            return "unverified", False
        model_id = row["model_id"]
        decisions = self.reviews.history(model_id)
        approved = bool(decisions and decisions[0].decision == "approve")
        runs = self.gate2.list_runs(model_id)
        report = gate_state(path, manifest, digest)
        if runs:
            latest = runs[0]
            if latest.verdict == "fail":
                return "failed", approved
            if latest.bundle_version and latest.bundle_version not in (
                manifest["version"], f"{manifest['id']}@{manifest['version']}"
            ):
                return "mismatch", approved
            if report != "mismatch":
                return ("passed" if latest.verdict == "pass" else "warn"), approved
        return report, approved

    def list_bundles(self):
        out = []
        if self.bundles.is_dir():
            for p in sorted(self.bundles.glob("*.zip")):
                if not BUNDLE_RE.fullmatch(p.name):
                    continue
                st = p.stat()
                item = {
                    "name": p.name,
                    "size_bytes": st.st_size,
                    "modified": time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(st.st_mtime)),
                }
                try:
                    m, digest = _inspect_bundle_cached(p)
                    item.update(
                        id=m["id"],
                        version=m["version"],
                        family=m["family"],
                        robot_id=m["robot_id"],
                        training_steps=m.get("training_steps"),
                        exec_steps=m.get("exec_steps"),
                        valid=True,
                    )
                    item["gate"], item["approved"] = self._deployment_checks(p, m, digest)
                except (BadZipFile, OSError, ValueError, KeyError, TypeError) as e:
                    item.update(valid=False, error=str(e))
                out.append(item)
        return out

    def begin_bundle(self, name):
        """Paths (partial, final) for an uploaded ZIP. Refuses to overwrite an existing bundle."""
        dest = self._bundle_path(name)
        self.bundles.mkdir(parents=True, exist_ok=True)
        if dest.exists():
            raise DeviceConflictError(f"bundle '{name}' đã có; đặt tên khác")
        return dest.with_name(f".{uuid.uuid4().hex}.part"), dest

    def delete_bundle(self, name):
        p = self._bundle_path(name)
        existed = p.is_file()
        p.unlink(missing_ok=True)
        p.with_name(p.name[:-4] + ".gate.json").unlink(missing_ok=True)
        return existed

    def deploy(self, device, bundle_name, display_name=None, notes=None, enable=True, force=False):
        """Validate the bundle, check it against the robot and Gate 2, then upload it. Returns the agent's model record."""
        path = self._bundle_path(bundle_name)
        if not path.is_file():
            raise InvalidDeviceError(f"không có bundle '{bundle_name}' trong {self.bundles}")
        with path.open("rb") as file:
            try:
                manifest = _deploy_module().inspect_bundle(file)
            except (BadZipFile, OSError, ValueError, KeyError, TypeError) as exc:
                raise InvalidDeviceError(f"bundle không hợp lệ: {exc}") from exc
            file.seek(0)
            digest = hashlib.file_digest(file, "sha256").hexdigest()
            gate, approved = self._deployment_checks(path, manifest, digest)
            if not approved:
                raise DeviceConflictError("Bundle cần được xuất từ checkpoint đã được Reviewer đồng ý")
            if gate != "passed" and not (force and gate == "warn"):
                raise DeviceConflictError(f"Jetson Check: {gate}. Cần kết quả đạt cho bundle này")
            return self._upload(device, file, manifest, display_name, notes, enable)

    def _upload(self, device, file, manifest, display_name, notes, enable):
        target = call(device, "GET", "/api/vla/target", timeout=10)
        allowed_robots = {target.get("robotId"), *(target.get("robotIds") or [])} - {None}
        if manifest["robot_id"] not in allowed_robots:
            shown = ", ".join(sorted(str(r) for r in allowed_robots)) or str(target.get("robotId"))
            raise InvalidDeviceError(
                f"bundle dành cho robot '{manifest['robot_id']}' nhưng robot này là '{shown}'"
            )
        # Check the token before streaming gigabytes: id 0 never exists, so a valid token gets 404.
        try:
            call(device, "PUT", "/api/vla/bundles/0", {}, 10)
        except RemoteDeviceError as e:
            if e.status != 404:
                raise
        limit = target.get("bundleMaxBytes")
        if limit and os.fstat(file.fileno()).st_size > limit:
            raise InvalidDeviceError("bundle lớn hơn giới hạn VLA_BUNDLE_MAX_BYTES của robot")
        fields = {"isEnabled": "true" if enable else "false"}
        if display_name:
            fields["displayName"] = display_name
        if notes:
            fields["notes"] = notes
        with ZipFile(file) as archive:
            body = _MultipartBody(
                archive, ["manifest.json", *sorted(set(archive.namelist()) - {"manifest.json"})], fields
            )
            conn, prefix = _connect(device, UPLOAD_TIMEOUT)
            try:
                conn.putrequest("POST", prefix + "/api/vla/bundles")
                conn.putheader("Content-Type", f"multipart/form-data; boundary={body.boundary}")
                conn.putheader("Content-Length", str(body.length))
                for k, v in _headers(device).items():
                    conn.putheader(k, v)
                conn.endheaders()
                for chunk in body:
                    conn.send(chunk)
                return _read(conn.getresponse())
            except (OSError, http.client.HTTPException) as e:
                # The agent may have refused (401, 413...) and closed the socket while we were still sending.
                try:
                    _read(conn.getresponse())
                except RemoteDeviceError:
                    raise
                except (OSError, http.client.HTTPException):
                    pass
                raise RemoteDeviceError(f"upload tới robot thất bại: {e}") from e
            finally:
                conn.close()

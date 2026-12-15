"""Robot devices and VLA bundle deployment over HTTP (replaces the SSH/scp scripts/deploy_jetson.py flow).

A *device* is one robot-agent (Robot-Agent-Monitor-Rust) reachable by URL. The studio stores its URL and an optional
management token (agent VLA_MODEL_TOKEN) in the `device` table, which is user data and survives reindex. The token is
never returned by the API. Bundles are ZIPs exported by scripts/export_bundle.py and live in STUDIO_BUNDLES_DIR;
deploying streams the ZIP's files to the agent's POST /api/vla/bundles, so nothing is buffered in memory.

Gate 2 (ADR-010) still applies: a bundle is deployed only with a matching passed report `<bundle>.gate.json`
({status, bundle_sha256, id, version, robot_id}), unless the caller passes force=True (logged)."""
import hashlib
import http.client
import importlib.util
import json
import re
import time
import uuid
from urllib.parse import urlsplit
from zipfile import BadZipFile, ZipFile

from . import config as C
from . import db

ID_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{1,40}$")
BUNDLE_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,100}\.zip$")
CHUNK = 1024 * 1024
TIMEOUT = 30           # seconds for a normal call
UPLOAD_TIMEOUT = 3600  # seconds of silence tolerated while the agent verifies a large bundle


class Invalid(ValueError):
    """HTTP 400."""


class Conflict(ValueError):
    """HTTP 409."""


class Remote(RuntimeError):
    """The robot agent refused or could not be reached. `status` is the agent's HTTP status (None if unreachable)."""

    def __init__(self, message, status=None):
        super().__init__(message)
        self.status = status


def now():
    return time.strftime("%Y-%m-%dT%H:%M:%S")


# ---------------------------------------------------------------------------------------------- device records
def _clean_url(value):
    url = str(value or "").strip().rstrip("/")
    parts = urlsplit(url)
    if parts.scheme not in ("http", "https") or not parts.hostname or parts.username or parts.query or parts.fragment:
        raise Invalid("url phải dạng http(s)://host[:port][/prefix], không kèm tài khoản hay query")
    return url


def _public(row):
    return {k: row[k] for k in ("id", "name", "url", "robot_id", "notes", "created", "updated")} | {"has_token": bool(row["token"])}


def list_devices():
    with db.session() as con:
        return [_public(r) for r in db.rows(con, "SELECT * FROM device ORDER BY name, id")]


def get_device(did, con=None):
    if con is None:
        with db.session() as c:
            return get_device(did, c)
    return db.one(con, "SELECT * FROM device WHERE id=?", (did,))


def create_device(data):
    did = str(data.get("id") or "").strip()
    if not ID_RE.match(did):
        raise Invalid("id gồm chữ thường/số/_/- (2–41 ký tự)")
    name = str(data.get("name") or "").strip()
    if not name:
        raise Invalid("tên là bắt buộc")
    url = _clean_url(data.get("url"))
    with db.session() as con:
        if get_device(did, con):
            raise Conflict(f"device '{did}' đã tồn tại")
        con.execute("INSERT INTO device (id, name, url, robot_id, token, notes, created, updated) VALUES (?,?,?,?,?,?,?,?)",
                    (did, name, url, (data.get("robot_id") or None), (data.get("token") or None), (data.get("notes") or None), now(), now()))
    return did


def update_device(did, patch):
    with db.session() as con:
        row = get_device(did, con)
        if not row:
            return None
        vals = {}
        if "name" in patch:
            if not str(patch["name"] or "").strip():
                raise Invalid("tên là bắt buộc")
            vals["name"] = patch["name"].strip()
        if "url" in patch:
            vals["url"] = _clean_url(patch["url"])
        for k in ("robot_id", "notes"):
            if k in patch:
                vals[k] = patch[k] or None
        if "token" in patch and patch["token"] is not None:   # omit/null keeps the token; "" clears it
            vals["token"] = patch["token"] or None
        if vals:
            cols = ", ".join(f"{k}=?" for k in vals)
            con.execute(f"UPDATE device SET {cols}, updated=? WHERE id=?", (*vals.values(), now(), did))
    return did


def delete_device(did):
    with db.session() as con:
        return con.execute("DELETE FROM device WHERE id=?", (did,)).rowcount > 0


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
        raise Remote(msg or f"robot trả lỗi HTTP {resp.status}", resp.status)
    return body


def call(device, method, path, body=None, timeout=TIMEOUT):
    conn, prefix = _connect(device, timeout)
    try:
        data = json.dumps(body).encode() if body is not None else None
        conn.request(method, prefix + path, body=data, headers=_headers(device, {"Content-Type": "application/json"} if data else None))
        return _read(conn.getresponse())
    except (OSError, http.client.HTTPException) as e:
        raise Remote(f"không kết nối được robot ({device['url']}): {e}") from e
    finally:
        conn.close()


def status(device):
    """Reachability plus what the agent reports; never raises."""
    try:
        target = call(device, "GET", "/api/vla/target", timeout=5)
        return {"online": True, **target}
    except Remote as e:
        return {"online": False, "error": str(e)}


# ---------------------------------------------------------------------------------------------- bundles
def _deploy_module():
    spec = importlib.util.spec_from_file_location("studio_deploy_jetson", C.ROOT / "scripts" / "deploy_jetson.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _bundle_path(name):
    if not BUNDLE_RE.match(name or ""):
        raise Invalid("tên bundle phải là file .zip (chữ, số, _ - .)")
    return C.BUNDLES / name


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(CHUNK):
            h.update(chunk)
    return h.hexdigest()


_BUNDLE_CACHE: dict[tuple[str, int, int], dict] = {}


def _inspect_bundle_cached(p):
    st = p.stat()
    key = (str(p), st.st_size, st.st_mtime_ns)
    if key in _BUNDLE_CACHE:
        return _BUNDLE_CACHE[key]
    m = _deploy_module().inspect_bundle(p)
    _BUNDLE_CACHE[key] = m
    return m


def list_bundles():
    out = []
    if C.BUNDLES.is_dir():
        for p in sorted(C.BUNDLES.glob("*.zip")):
            st = p.stat()
            item = {"name": p.name, "size_bytes": st.st_size, "modified": time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(st.st_mtime))}
            try:
                m = _inspect_bundle_cached(p)
                item.update(id=m["id"], version=m["version"], family=m["family"], robot_id=m["robot_id"],
                            training_steps=m.get("training_steps"), exec_steps=m.get("exec_steps"), valid=True)
                item["gate"] = gate_state(p, m)
            except (BadZipFile, OSError, ValueError, KeyError, TypeError) as e:
                item.update(valid=False, error=str(e))
            out.append(item)
    return out


def gate_state(path, manifest):
    """'passed' when <bundle>.gate.json matches this exact bundle, 'mismatch' when it does not, else 'missing'."""
    report = path.with_name(path.name[:-4] + ".gate.json")
    if not report.is_file():
        return "missing"
    try:
        r = json.loads(report.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return "mismatch"
    ok = (r.get("status") == "passed" and r.get("bundle_sha256") == sha256_file(path)
          and all(r.get(k) == manifest[k] for k in ("id", "version", "robot_id")))
    return "passed" if ok else "mismatch"


def begin_bundle(name):
    """Paths (partial, final) for an uploaded ZIP. Refuses to overwrite an existing bundle."""
    dest = _bundle_path(name)
    C.BUNDLES.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        raise Conflict(f"bundle '{name}' đã có; đặt tên khác")
    return dest.with_suffix(".part"), dest


def finish_bundle(tmp, dest):
    """Validate a fully written upload and move it into place; the partial file is always removed."""
    try:
        _deploy_module().inspect_bundle(tmp)
        tmp.replace(dest)
    except (BadZipFile, ValueError, KeyError, TypeError) as e:
        raise Invalid(f"bundle không hợp lệ: {e}") from e
    finally:
        tmp.unlink(missing_ok=True)
    return dest.name


def delete_bundle(name):
    p = _bundle_path(name)
    existed = p.is_file()
    p.unlink(missing_ok=True)
    p.with_name(p.name[:-4] + ".gate.json").unlink(missing_ok=True)
    return existed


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
            h = (f'--{self.boundary}\r\nContent-Disposition: form-data; name="files"; filename="{n}"\r\n'
                 "Content-Type: application/octet-stream\r\n\r\n").encode()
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


def deploy(device, bundle_name, display_name=None, notes=None, enable=True, force=False):
    """Validate the bundle, check it against the robot and Gate 2, then upload it. Returns the agent's model record."""
    path = _bundle_path(bundle_name)
    if not path.is_file():
        raise Invalid(f"không có bundle '{bundle_name}' trong {C.rel(C.BUNDLES)}")
    try:
        manifest = _deploy_module().inspect_bundle(path)
    except (BadZipFile, OSError, ValueError, KeyError, TypeError) as e:
        raise Invalid(f"bundle không hợp lệ: {e}") from e
    target = call(device, "GET", "/api/vla/target", timeout=10)
    if target.get("robotId") != manifest["robot_id"]:
        raise Invalid(f"bundle dành cho robot '{manifest['robot_id']}' nhưng robot này là '{target.get('robotId')}'")
    gate = gate_state(path, manifest)
    if gate != "passed":
        if not force:
            raise Invalid("cần report Gate 2 đã passed khớp bundle (file <bundle>.gate.json), hoặc deploy với force")
        print(f"WARNING: Gate 2 override deploying {path.name} to {device['id']} ({gate})", flush=True)
    # Check the token before streaming gigabytes: id 0 never exists, so a valid token gets 404.
    try:
        call(device, "PUT", "/api/vla/bundles/0", {}, 10)
    except Remote as e:
        if e.status != 404:
            raise
    limit = target.get("bundleMaxBytes")
    if limit and path.stat().st_size > limit:
        raise Invalid("bundle lớn hơn giới hạn VLA_BUNDLE_MAX_BYTES của robot")
    fields = {"isEnabled": "true" if enable else "false"}
    if display_name:
        fields["displayName"] = display_name
    if notes:
        fields["notes"] = notes
    with ZipFile(path) as archive:
        body = _MultipartBody(archive, ["manifest.json", *sorted(set(archive.namelist()) - {"manifest.json"})], fields)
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
            except Remote:
                raise
            except (OSError, http.client.HTTPException):
                pass
            raise Remote(f"upload tới robot thất bại: {e}") from e
        finally:
            conn.close()

"""Put a bundle ZIP on the Jetson through its web upload API and enable that version (no SSH).

`POST <agent-url>/bundles` (multipart, part `archive` = the ZIP, field `isEnabled`), then `PUT <agent-url>/bundles/{id}`
`{"isEnabled": true}` when the backend registered it disabled (it does when another version of the same id is enabled).
The same id@version already there (409) is used as it is: the backend checks every file's SHA-256 against the manifest
at upload, so a version on the Jetson is that bundle. curl streams the ZIP (GR00T bundles are ~11 GB).
"""

import argparse
import json
import subprocess
import sys
import tempfile
import time
import zipfile
from pathlib import Path
from urllib.request import Request, urlopen


def call(method, url, body=None, timeout=60):
    data = None if body is None else json.dumps(body).encode()
    req = Request(url, data=data, method=method, headers={"Content-Type": "application/json"} if data else {})
    with urlopen(req, timeout=timeout) as r:
        return json.loads(r.read() or b"null")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bundle", type=Path, required=True, help="bundle ZIP")
    ap.add_argument("--agent-url", required=True, help="Jetson base URL up to /api/vla")
    ap.add_argument("--curl", default="curl")
    ap.add_argument("--load-timeout", type=float, default=900, help="seconds to wait for the Jetson to load it")
    args = ap.parse_args()
    base = args.agent_url.rstrip("/")
    with zipfile.ZipFile(args.bundle) as z:
        manifest = json.loads(z.read("manifest.json"))
    key = f"{manifest['id']}@{manifest['version']}"
    # already there (the backend checked every file's SHA-256 at its upload): no 11 GB upload just to get a 409
    have = next((m for m in call("GET", f"{base}/bundles") if m.get("key") == key), None)
    if have is not None and have.get("status") in ("ready", "loading"):
        print(f"[upload] {key} is already on the Jetson ({have.get('status')}): not uploading again", flush=True)
        if not have.get("isEnabled"):
            have = call("PUT", f"{base}/bundles/{have['id']}", {"isEnabled": True})
        t0 = time.time()
        while have.get("status") == "loading" and time.time() - t0 < args.load_timeout:
            time.sleep(10)
            have = call("GET", f"{base}/bundles/{have['id']}")
        if have.get("status") != "ready":
            sys.exit(f"[upload] the Jetson has not loaded {key}: status {have.get('status')}")
        print(f"[upload] {key}: ready", flush=True)
        return
    print(f"[upload] {args.bundle.name} ({args.bundle.stat().st_size / 1e9:.1f} GB) as {key} -> {base}/bundles", flush=True)
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "response.json"
        cp = subprocess.run([args.curl, "-sS", "-o", str(out), "-w", "%{http_code}", "--speed-limit", "100000",
                             "--speed-time", "120", "-F", "isEnabled=true", "-F", f"archive=@{args.bundle}",
                             f"{base}/bundles"], capture_output=True, text=True)
        status = cp.stdout.strip()
        body = out.read_text(encoding="utf-8", errors="replace") if out.exists() else ""
    if cp.returncode != 0:
        sys.exit(f"[upload] curl failed ({cp.returncode}): {cp.stderr.strip()}")
    if status == "409":
        print(f"[upload] {key} is already on the Jetson: using it", flush=True)
        rows = call("GET", f"{base}/bundles")
        model = next((m for m in rows if m.get("key") == key), None)
        if model is None:
            sys.exit(f"[upload] 409 but {key} is not in the bundle list")
    elif status == "201":
        model = json.loads(body)
    else:
        sys.exit(f"[upload] HTTP {status}: {body[:500]}")
    if not model.get("isEnabled"):
        model = call("PUT", f"{base}/bundles/{model['id']}", {"isEnabled": True})
    print(f"[upload] {key}: enabled, status {model.get('status')}", flush=True)
    t0 = time.time()
    while model.get("status") == "loading" and time.time() - t0 < args.load_timeout:
        time.sleep(10)
        model = call("GET", f"{base}/bundles/{model['id']}")
    print(f"[upload] {key}: {model.get('status')} after {time.time() - t0:.0f} s", flush=True)
    if model.get("status") != "ready":
        sys.exit(f"[upload] the Jetson has not loaded {key}: status {model.get('status')}")


if __name__ == "__main__":
    main()

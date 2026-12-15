"""Upload a verified ONNX bundle to the matching robot-agent service."""
import argparse
import hashlib
import json
import math
import re
import stat
import subprocess
import sys
from pathlib import Path
from zipfile import BadZipFile, ZipFile


def inspect_bundle(bundle):
    with ZipFile(bundle) as archive:
        names = archive.namelist()
        if len(names) != len(set(names)) or "manifest.json" not in names:
            raise ValueError("Expected one manifest and unique ZIP entries")
        for item in archive.infolist():
            kind = stat.S_IFMT(item.external_attr >> 16)
            if kind not in (0, stat.S_IFREG) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", item.filename):
                raise ValueError("Bundle entries must be regular files at the ZIP root")
        if archive.getinfo("manifest.json").file_size > 1024 * 1024:
            raise ValueError("Manifest exceeds size limit")
        manifest = json.loads(archive.read("manifest.json"))
        if manifest.get("schema") != 3 or manifest.get("family") not in ("act", "smolvla", "groot", "turbovla"):
            raise ValueError("Unsupported manifest schema or family")
        hz = manifest.get("control_hz")
        if type(hz) not in (int, float) or not math.isfinite(hz) or hz <= 0:
            raise ValueError("Manifest control_hz must be a finite positive number")
        for key in ("id", "version", "robot_id"):
            if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,127}", manifest[key]):
                raise ValueError(f"Invalid manifest {key}")
        hashes = manifest["sha256"]
        if set(hashes) != set(names) - {"manifest.json"} or not hashes:
            raise ValueError("Manifest must hash all bundle files")
        for name, digest in hashes.items():
            with archive.open(name) as file:
                if hashlib.file_digest(file, "sha256").hexdigest() != digest:
                    raise ValueError(f"Checksum mismatch for {name}")
        return manifest


def check_gate(args, manifest, digest):
    report = {}
    if args.gate_report:
        report = json.loads(args.gate_report.read_text(encoding="utf-8"))
    if report.get("status") == "passed" and report.get("bundle_sha256") == digest and all(
        report.get(key) == manifest[key] for key in ("id", "version", "robot_id")
    ):
        return
    if args.force:
        print(f"WARNING: Gate 2 override for {manifest['robot_id']}/{manifest['id']}/{manifest['version']}", flush=True)
    else:
        raise ValueError("A matching Gate 2 pass report is required (or pass --force to override)")


REMOTE_INSTALL = r"""
set -euo pipefail
stage=$1 expected=$2 id=$3 version=$4 family=$5 robot=$6 port=$7 timeout=$8
root="$HOME/robot-agent-monitor/models"
base="http://127.0.0.1:$port/api/vla"
unit=robot-agent-monitor-backend.service
restart_backend() {
    if [ "$(systemctl show "$unit" -p LoadState --value)" = "loaded" ]; then
        if [ -t 0 ]; then
            sudo systemctl restart "$unit"
        else
            if ! sudo -n systemctl restart "$unit"; then
                echo "Restarting the system service requires sudo. Run deploy_jetson.py from an interactive terminal." >&2
                return 1
            fi
        fi
    else
        systemctl --user restart "$unit"
    fi
}
dest="$root/$id/$version"
added=0
retired=""
cleanup() {
    rc=$?
    if [ "$rc" -ne 0 ]; then
        restore=0
        if [ "$added" -eq 1 ]; then
            mv -- "$dest" "$stage/rejected"
            restore=1
        fi
        if [ -n "$retired" ]; then
            for previous in "$retired/"*; do
                if [ -e "$previous" ] || [ -L "$previous" ]; then
                    mv -- "$previous" "$root/$id/"
                    restore=1
                fi
            done
        fi
        if [ "$restore" -eq 1 ]; then restart_backend || true; fi
    fi
    rm -f -- "$stage/bundle.zip"
    rm -f -- "$stage/install.sh"
    # A private directory created by mktemp on this host.
    rm -rf -- "$stage"
    exit "$rc"
}
trap cleanup EXIT
umask 077
mkdir -p -- "$root"
exec 9>"$root/.deploy.lock"
flock 9

# robotIds: every robot the robot-agent serves (VLA_EXTRA_ROBOTS); robotId alone on older builds
if ! curl -fsS --max-time 3 "$base/target" | jq -e --arg robot "$robot" '([.robotId] + (.robotIds // [])) | index($robot) != null' >/dev/null; then
    echo "Robot agent target does not match $robot or is unavailable" >&2
    exit 1
fi

printf '%s  %s\n' "$expected" "$stage/bundle.zip" | sha256sum --check --status
mkdir -- "$stage/content"
unzip -q "$stage/bundle.zip" -d "$stage/content"
verify_files() (
    cd -- "$1"
    jq -r '.sha256 | to_entries[] | "\(.value)  \(.key)"' manifest.json | sha256sum --check --status
)
verify_files "$stage/content"
mkdir -p -- "$root/$id"
if [ -e "$dest" ]; then
    cmp -s "$dest/manifest.json" "$stage/content/manifest.json" && verify_files "$dest" || {
        echo "Version $id/$version already exists with different contents" >&2
        exit 1
    }
else
    mv -- "$stage/content" "$dest"
    added=1
fi
mkdir -p -- "$root/../model-backups/$id"
retired=$(mktemp -d "$root/../model-backups/$id/deploy.XXXXXXXX")
for previous in "$root/$id/"*; do
    if [ -d "$previous" ] && [ "$previous" != "$dest" ]; then
        mv -- "$previous" "$retired/"
    fi
done
echo "Previous versions saved in $retired"
restart_backend
echo "Waiting for $id/$version to finish loading..."
deadline=$((SECONDS + timeout))
enabled=0
while ((SECONDS < deadline)); do
    # The backend registers a new version as disabled while another version of the same id is enabled in its database,
    # even when that version's files were just retired: enable this one explicitly.
    row=$(curl -fs --max-time 5 "$base/bundles" |
        jq -c --arg id "$id" --arg version "$version" '.[] | select(.profileId == $id and .version == $version)' || true)
    if [ -n "$row" ]; then
        state=$(jq -r '.status' <<<"$row")
        if [ "$state" = failed ]; then
            echo "Backend could not load $id/$version: $(jq -r '.error' <<<"$row")" >&2
            exit 1
        fi
        if [ "$enabled" -eq 0 ] && [ "$(jq -r '.isEnabled' <<<"$row")" = false ]; then
            echo "Enabling $id/$version..."
            curl -fsS --max-time 300 -X PUT -H 'Content-Type: application/json' -d '{"isEnabled":true}'                 "$base/bundles/$(jq -r '.id' <<<"$row")" >/dev/null
            enabled=1
        fi
    fi
    if curl -fs --max-time 2 "$base/models" |
        jq -e --arg id "$id" --arg version "$version" --arg family "$family" \
          'any(.[]; .id == $id and .version == $version and .model == $family)' >/dev/null; then
        echo "Deployed $robot/$id/$version"
        exit 0
    fi
    sleep 1
done
echo "Backend did not advertise $id/$version" >&2
exit 1
"""


def deploy(args, bundle, manifest, digest):
    target = f"{args.user}@{args.host}"
    ssh_options = ["-o", "BatchMode=yes"]
    if args.identity_file:
        ssh_options.extend(["-i", str(args.identity_file.resolve(strict=True))])
    ssh = ["ssh", *ssh_options, "--", target]
    robot = manifest["robot_id"]
    script = (
        f'curl -fsS --max-time 3 http://127.0.0.1:{args.port}/api/vla/target | '
        f'jq -e --arg robot {robot} \'([.robotId] + (.robotIds // [])) | index($robot) != null\' >/dev/null || '
        f'{{ echo "Robot agent target does not match {robot} or is unavailable" >&2; exit 1; }}; '
        'umask 077; mkdir -p "$HOME/robot-agent-monitor/models"; '
        'cd "$HOME/robot-agent-monitor/models" && mktemp -d .deploy.XXXXXXXX'
    )
    result = subprocess.run([*ssh, script], check=True, stdout=subprocess.PIPE, text=True)
    staging = result.stdout.strip()
    if not re.fullmatch(r"\.deploy\.[A-Za-z0-9]{8}", staging):
        raise ValueError("Jetson returned an invalid staging directory")
    relative = f"robot-agent-monitor/models/{staging}"
    try:
        subprocess.run(["scp", *ssh_options, "--", f"./{bundle.name}", f"{target}:{relative}/bundle.zip"],
                       cwd=bundle.parent, check=True)
        subprocess.run([*ssh, f'umask 077; cat > "$HOME/{relative}/install.sh"'],
                       input=REMOTE_INSTALL.encode("utf-8"), check=True)
        install_ssh = ["ssh", *(["-t"] if sys.stdin.isatty() else []), *ssh_options, "--", target]
        subprocess.run([*install_ssh, f'bash "$HOME/{relative}/install.sh" "$HOME/{relative}"',
                        digest, manifest["id"], manifest["version"], manifest["family"],
                        manifest["robot_id"], str(args.port), str(args.ready_timeout)], check=True)
    finally:
        # Remove a leftover upload if scp or SSH failed before the install trap was active.
        subprocess.run([*ssh, f'rm -f -- "$HOME/{relative}/bundle.zip" "$HOME/{relative}/install.sh"; rmdir -- "$HOME/{relative}" 2>/dev/null || true'],
                       check=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--host", required=True, help="Jetson hostname, SSH alias or IPv4 address")
    parser.add_argument("--user", required=True)
    parser.add_argument("--ready-timeout", type=int, default=900, help="Seconds to wait for ONNX warmup after restart")
    parser.add_argument("--port", type=int, default=8080, help="Jetson backend loopback HTTP port")
    parser.add_argument("--require-gate2", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--identity-file", type=Path, help="SSH private key path")
    parser.add_argument("--gate-report", type=Path)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9.-]*", args.host) or not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_-]*", args.user):
        parser.error("Invalid SSH host or user")
    if args.ready_timeout <= 0:
        parser.error("--ready-timeout must be positive")
    if not 1 <= args.port <= 65535:
        parser.error("Invalid backend port")
    try:
        bundle = args.bundle.resolve()
        manifest = inspect_bundle(bundle)
        with bundle.open("rb") as file:
            digest = hashlib.file_digest(file, "sha256").hexdigest()
        check_gate(args, manifest, digest)
        deploy(args, bundle, manifest, digest)
    except (BadZipFile, OSError, ValueError, KeyError, TypeError, subprocess.CalledProcessError) as exc:
        parser.exit(1, f"Deploy failed: {exc}\n")


if __name__ == "__main__":
    main()

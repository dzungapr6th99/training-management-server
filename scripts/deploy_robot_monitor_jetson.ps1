<#
.SYNOPSIS
Deploy Robot-Agent-Monitor-Rust (ros2,onnx) and Robot-Agent-Monitor-Frontend to Jetson,
build them natively on Jetson, configure systemd user services, and optionally deploy an ONNX bundle.
#>
param(
    [string]$HostName = "192.168.1.246",
    [string]$User = "dzungapr6th",
    [string]$SshKey = "$env:USERPROFILE\.ssh\id_ed25519_jetson",
    [ValidateSet("release", "debug")]
    [string]$BuildMode = "release",
    [string]$Bundle = "",
    [switch]$SkipBuild
)

$ErrorActionPreference = "Stop"

$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$RustDir = Join-Path $RepoRoot "apps\Robot\Robot-Agent-Monitor-Rust"
$FrontendDir = Join-Path $RepoRoot "apps\Robot\Robot-Agent-Monitor-Frontend"
$Target = "$User@$HostName"

if (-not (Test-Path $RustDir)) { throw "Missing Rust directory: $RustDir" }
if (-not (Test-Path $FrontendDir)) { throw "Missing Frontend directory: $FrontendDir" }
if ($Bundle -and -not (Test-Path $Bundle)) { throw "Missing bundle ZIP: $Bundle" }

$SshOpts = @("-o", "BatchMode=yes", "-o", "ConnectTimeout=10")
if ($SshKey -and (Test-Path $SshKey)) {
    $SshOpts += @("-i", $SshKey)
}

$TempDir = Join-Path ([System.IO.Path]::GetTempPath()) ("jetson-deploy-" + [System.Guid]::NewGuid().ToString("N").Substring(0, 8))
New-Item -ItemType Directory -Path $TempDir -Force | Out-Null

try {
    $RustTar = Join-Path $TempDir "rust.tar.gz"
    $FrontendTar = Join-Path $TempDir "frontend.tar.gz"

    Write-Host "[1/4] Packaging Rust backend and Next.js frontend..."
    & tar -C $RustDir --exclude=target --exclude=bin --exclude=data -czf $RustTar .
    if ($LASTEXITCODE -ne 0) { throw "Failed to archive Rust backend" }

    & tar -C $FrontendDir --exclude=node_modules --exclude=.next --exclude=appsettings.json --exclude=playwright-report --exclude=test-results -czf $FrontendTar .
    if ($LASTEXITCODE -ne 0) { throw "Failed to archive Frontend" }

    Write-Host "[2/4] Uploading archives to $Target..."
    & ssh @SshOpts $Target "mkdir -p ~/robot-agent-monitor/.staging"
    if ($LASTEXITCODE -ne 0) { throw "SSH connection failed" }

    $FilesToCopy = @($RustTar, $FrontendTar)
    if ($Bundle) {
        $BundleCopy = Join-Path $TempDir "bundle.zip"
        Copy-Item -Path $Bundle -Destination $BundleCopy -Force
        $FilesToCopy += $BundleCopy
    }
    & scp @SshOpts @FilesToCopy "${Target}:~/robot-agent-monitor/.staging/"
    if ($LASTEXITCODE -ne 0) { throw "SCP upload failed" }

    Write-Host "[3/4] Extracting, building, and starting systemd user services on Jetson..."
    $BuildFlag = $BuildMode
    $SkipFlag = if ($SkipBuild) { "1" } else { "0" }
    $HasBundle = if ($Bundle) { "1" } else { "0" }

    $RemoteScript = @'
set -euo pipefail
BUILD_MODE="__BUILD_MODE__"
SKIP_BUILD="__SKIP_BUILD__"
HAS_BUNDLE="__HAS_BUNDLE__"
HOST_IP="__HOST_IP__"

ROOT="$HOME/robot-agent-monitor"
STAGE="$ROOT/.staging"
mkdir -p "$ROOT/backend" "$ROOT/frontend" "$ROOT/models" "$ROOT/logs" "$HOME/.config/systemd/user"

tar -xzf "$STAGE/rust.tar.gz" -C "$ROOT/backend"
tar -xzf "$STAGE/frontend.tar.gz" -C "$ROOT/frontend"

# Ensure ONNX Runtime (API 22+ for ort 2.0.0-rc.12) is installed
ORT_DIR="$ROOT/.tools/onnxruntime"
ORT_LIB="$ORT_DIR/lib/libonnxruntime.so"
if [ ! -f "$ORT_LIB" ]; then
    echo "Installing onnxruntime 1.22.0 (linux-aarch64) from PyPI wheel..."
    ORT_WHL="$STAGE/onnxruntime.whl"
    curl -fsSL -o "$ORT_WHL" "https://files.pythonhosted.org/packages/54/ab/fd9a3b5285008c060618be92e475337fcfbf8689787953d37273f7b52ab0/onnxruntime-1.22.0-cp310-cp310-manylinux_2_27_aarch64.manylinux_2_28_aarch64.whl"
    rm -rf "$ORT_DIR"
    mkdir -p "$ORT_DIR/lib" "$STAGE/ort_unpack"
    unzip -qo "$ORT_WHL" "onnxruntime/capi/libonnxruntime.so*" -d "$STAGE/ort_unpack"
    cp -a "$STAGE/ort_unpack"/onnxruntime/capi/libonnxruntime.so* "$ORT_DIR/lib/"
    SO_FILE="$(ls "$ORT_DIR/lib"/libonnxruntime.so.* | head -n 1)"
    ln -sf "$(basename "$SO_FILE")" "$ORT_LIB"
fi

# Update start-backend.sh (keep ROS_DISTRO fallback jazzy)
cp "$ROOT/backend/deploy/jetson-home/start-backend.sh" "$ROOT/start-backend.sh"
chmod +x "$ROOT/start-backend.sh"

# Ensure backend.env has required ONNX/WebRTC defaults without clobbering existing settings
touch "$ROOT/backend.env"
ensure_env() {
    local key="$1" val="$2"
    if ! grep -qE "^${key}=" "$ROOT/backend.env"; then
        echo "${key}=${val}" >> "$ROOT/backend.env"
    fi
}
ensure_env "VLA_ROBOT_ID" "yellowarm_orca_dual"
ensure_env "VLA_SIM_NAMESPACE" "/yellowarm_sim"
ensure_env "VLA_MODELS_DIR" "$ROOT/models"
ensure_env "ORT_DYLIB_PATH" "$ORT_LIB"
ensure_env "ORT_PROVIDER" "auto"
ensure_env "WEBRTC_UDP_PORT_RANGE" "50000-50063"
ensure_env "REALTIME_ALLOWED_ORIGINS" "http://${HOST_IP}:3000"

# Ensure frontend appsettings.json exists
if [ ! -f "$ROOT/frontend/appsettings.json" ]; then
    cat > "$ROOT/frontend/appsettings.json" <<EOF
{
  "BACKEND_URL": "http://127.0.0.1:8080",
  "NEXT_PUBLIC_API_BASE_URL": "/backend",
  "NEXT_PUBLIC_URDF_MAX_BYTES": 10485760,
  "ALLOWED_DEV_ORIGINS": ["127.0.0.1", "localhost"],
  "FRONTEND_HOST": "${HOST_IP}",
  "FRONTEND_PORT": 3000,
  "BACKEND_PROXY_TIMEOUT_MS": 750000
}
EOF
fi

if [ "$SKIP_BUILD" != "1" ]; then
    echo "Building Rust backend ($BUILD_MODE, features=ros2,onnx)..."
    cd "$ROOT/backend"
    export CARGO_HOME="$ROOT/.tools/cargo"
    export RUSTUP_HOME="$ROOT/.tools/rustup"
    export PATH="$CARGO_HOME/bin:$PATH"
    set +u
    source "/opt/ros/${ROS_DISTRO:-jazzy}/setup.bash"
    set -u
    if [ "$BUILD_MODE" = "release" ]; then
        cargo build --release --locked -p robot-agent --features ros2,onnx
        install -Dm755 target/release/robot-agent bin/robot-agent
    else
        cargo build --locked -p robot-agent --features ros2,onnx
        install -Dm755 target/debug/robot-agent bin/robot-agent
    fi

    echo "Building Next.js frontend..."
    cd "$ROOT/frontend"
    export PATH="$ROOT/.tools/node/bin:$PATH"
    export NEXT_TELEMETRY_DISABLED=1
    npm ci --no-audit --no-fund
    npm run build
fi

# Install optional model bundle if uploaded
if [ "$HAS_BUNDLE" = "1" ] && [ -f "$STAGE/bundle.zip" ]; then
    mkdir -p "$STAGE/bundle"
    unzip -qo "$STAGE/bundle.zip" -d "$STAGE/bundle"
    (
        cd "$STAGE/bundle"
        jq -r '.sha256 | to_entries[] | "\(.value)  \(.key)"' manifest.json | sha256sum --check --status
    )
    read -r B_ID B_VER B_ROBOT < <(jq -r '[.id, .version, .robot_id] | @tsv' "$STAGE/bundle/manifest.json")
    echo "Installing bundle $B_ROBOT/$B_ID/$B_VER..."
    mkdir -p "$ROOT/models/$B_ID"
    rm -rf "$ROOT/models/$B_ID/$B_VER"
    mv "$STAGE/bundle" "$ROOT/models/$B_ID/$B_VER"
fi

# Install systemd user units
cp "$ROOT/backend/deploy/jetson-home/robot-agent-monitor-backend.service" "$HOME/.config/systemd/user/"
cp "$ROOT/backend/deploy/jetson-home/robot-agent-monitor-frontend.service" "$HOME/.config/systemd/user/"
systemctl --user daemon-reload
systemctl --user stop robot-agent-monitor-backend.service robot-agent-monitor-frontend.service || true
# Stop any legacy manual processes holding ports 8080/3000 before starting systemd units
pkill -f "$ROOT/backend/bin/robot-agent" || true
pkill -f "next-server" || true
sleep 1
systemctl --user enable robot-agent-monitor-backend.service robot-agent-monitor-frontend.service
systemctl --user restart robot-agent-monitor-backend.service
systemctl --user restart robot-agent-monitor-frontend.service

rm -rf "$STAGE"

echo "Waiting for backend & frontend health..."
for i in $(seq 1 30); do
    if systemctl --user is-active --quiet robot-agent-monitor-backend.service &&
       systemctl --user is-active --quiet robot-agent-monitor-frontend.service &&
       curl -fsS --max-time 2 "http://127.0.0.1:8080/api/vla/target" >/dev/null &&
       curl -fsS --max-time 2 "http://${HOST_IP}:3000/" >/dev/null; then
        echo "=== DEPLOY OK ==="
        echo "Backend health: $(curl -fsS http://127.0.0.1:8080/api/health)"
        echo "VLA target:     $(curl -fsS http://127.0.0.1:8080/api/vla/target)"
        echo "VLA models:     $(curl -fsS http://127.0.0.1:8080/api/vla/models)"
        echo "Cameras:        $(curl -fsS http://127.0.0.1:8080/api/camera)"
        echo "ROS status:     $(curl -fsS http://127.0.0.1:8080/api/ros/status | jq -c '{running, domainId}')"
        echo "Frontend URL:   http://${HOST_IP}:3000/chat"
        exit 0
    fi
    sleep 1
done
echo "Health check timed out. Recent logs:" >&2
journalctl --user -u robot-agent-monitor-backend -n 30 --no-pager >&2 || true
journalctl --user -u robot-agent-monitor-frontend -n 30 --no-pager >&2 || true
exit 1
'@

    $RemoteScript = $RemoteScript.Replace("__BUILD_MODE__", $BuildFlag).Replace("__SKIP_BUILD__", $SkipFlag).Replace("__HAS_BUNDLE__", $HasBundle).Replace("__HOST_IP__", $HostName)
    $RemoteScript = $RemoteScript -replace "`r`n", "`n"

    $RemoteScript | & ssh @SshOpts $Target "bash -s"
    if ($LASTEXITCODE -ne 0) { throw "Remote deploy failed with exit code $LASTEXITCODE" }

    Write-Host "[4/4] Done! Open http://${HostName}:3000/chat"
}
finally {
    if (Test-Path $TempDir) {
        Remove-Item -Path $TempDir -Recurse -Force -ErrorAction SilentlyContinue
    }
}

[CmdletBinding()]
param(
    [string]$EnvFile,
    [string]$ModelZip,
    [string]$GateReport,
    [switch]$ForceDeploy
)

$ErrorActionPreference = "Stop"
$repo = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
if (-not $EnvFile) { $EnvFile = Join-Path $repo ".env_deploy" }
$settings = @{}
foreach ($line in Get-Content -LiteralPath $EnvFile) {
    if ($line -match '^\s*(#|$)') { continue }
    if ($line -notmatch '^\s*([A-Z][A-Z0-9_]*)\s*=\s*(.*?)\s*$') {
        throw "Expected KEY=value in $EnvFile"
    }
    $settings[$Matches[1]] = $Matches[2]
}
if (-not $ModelZip) { $ModelZip = $settings.MODEL_ZIP }

$envKeys = @(
    "ROS_DISTRO", "ROS_DOMAIN_ID", "ROS_AUTOMATIC_DISCOVERY_RANGE", "RMW_IMPLEMENTATION",
    "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "STUDIO_DUAL_EMBODIMENT"
)
foreach ($key in ($envKeys + @("ISAAC_SIM_DIR", "ROBOT_USD", "JETSON_AGENT_URL", "JETSON_AGENT_PROFILE"))) {
    if (-not $settings[$key]) { throw "Missing $key in $EnvFile" }
}

if (-not $settings.STUDIO_DESIGN_DIR) { $settings.STUDIO_DESIGN_DIR = "robot-resource" }
foreach ($key in @("STUDIO_DESIGN_DIR", "STUDIO_DUAL_EMBODIMENT", "ROBOT_USD")) {
    $path = $settings[$key]
    if (-not [IO.Path]::IsPathRooted($path)) { $path = Join-Path $repo $path }
    $settings[$key] = (Resolve-Path -LiteralPath $path).ProviderPath
}
$envKeys += "STUDIO_DESIGN_DIR"

$isaacPython = Join-Path $settings.ISAAC_SIM_DIR "python.bat"
$ros = Join-Path $settings.ISAAC_SIM_DIR "exts/isaacsim.ros2.core/$($settings.ROS_DISTRO)"
foreach ($path in @($isaacPython, "$ros/lib", "$ros/rclpy", $settings.STUDIO_DUAL_EMBODIMENT, $settings.ROBOT_USD)) {
    if (-not (Test-Path -LiteralPath $path)) { throw "Missing required path $path" }
}

$scriptsDir = Join-Path $repo "apps/Training-Management-Server/scripts"
if ($ModelZip) {
    $bundle = (Resolve-Path -LiteralPath $ModelZip).ProviderPath
    Add-Type -AssemblyName System.IO.Compression.FileSystem
    $archive = [IO.Compression.ZipFile]::OpenRead($bundle)
    try {
        $entry = $archive.GetEntry("manifest.json")
        if (-not $entry -or $entry.Length -gt 1MB) { throw "Invalid bundle manifest: $bundle" }
        $reader = [IO.StreamReader]::new($entry.Open())
        try { $manifest = $reader.ReadToEnd() | ConvertFrom-Json }
        finally { $reader.Dispose() }
    }
    finally { $archive.Dispose() }

    if ($manifest.family -ne "act" -or $manifest.robot_id -ne "yellowarm_orca_dual" -or
        $manifest.id -ne $settings.JETSON_AGENT_PROFILE -or $manifest.control_hz -ne 25) {
        throw "Expected a 25 Hz ACT bundle for yellowarm_orca_dual/$($settings.JETSON_AGENT_PROFILE)"
    }
    if (-not $settings.JETSON_SSH_USER) { throw "Missing JETSON_SSH_USER in $EnvFile" }
    $deployArgs = @(
        "--bundle", $bundle,
        "--host", ([uri]$settings.JETSON_AGENT_URL).Host,
        "--user", $settings.JETSON_SSH_USER
    )
    if ($settings.JETSON_SSH_IDENTITY) {
        $deployArgs += @("--identity-file", (Resolve-Path -LiteralPath $settings.JETSON_SSH_IDENTITY).ProviderPath)
    }
    if ($GateReport) { $deployArgs += @("--gate-report", $GateReport) }
    if ($ForceDeploy) { $deployArgs += "--force" }
    & (Join-Path $repo ".venv/Scripts/python.exe") (Join-Path $scriptsDir "deploy_jetson.py") @deployArgs
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    $settings.JETSON_AGENT_VERSION = $manifest.version
}
if (-not $settings.JETSON_AGENT_VERSION) { throw "Missing JETSON_AGENT_VERSION in $EnvFile" }

$models = Invoke-RestMethod -Uri "$($settings.JETSON_AGENT_URL.TrimEnd('/'))/models" -TimeoutSec 5
if (-not ($models | Where-Object { $_.id -eq $settings.JETSON_AGENT_PROFILE -and $_.version -eq $settings.JETSON_AGENT_VERSION })) {
    throw "Jetson did not advertise $($settings.JETSON_AGENT_PROFILE)/$($settings.JETSON_AGENT_VERSION)"
}

foreach ($key in $envKeys) {
    Set-Item -LiteralPath "Env:$key" -Value $settings[$key]
}
$env:PATH = "$ros/lib;$env:PATH"
$env:PYTHONPATH = "$ros/rclpy;$env:PYTHONPATH"

$logs = Join-Path $repo "logs"
New-Item -ItemType Directory -Force -Path $logs | Out-Null
$stamp = Get-Date -Format "yyyyMMdd_HHmmss_fff"
$run = Join-Path $logs "$($settings.JETSON_AGENT_PROFILE)_$($settings.JETSON_AGENT_VERSION)_n50.gui_$stamp"
$sim = Join-Path $scriptsDir "dual_orca_pick_sim.py"
$simArgs = @(
    "--robot-usd", $settings.ROBOT_USD,
    "--agent-url", $settings.JETSON_AGENT_URL,
    "--agent-profile", $settings.JETSON_AGENT_PROFILE,
    "--agent-version", $settings.JETSON_AGENT_VERSION,
    "--seed", "100000", "--episodes", "50", "--control-hz", "25",
    "--exec-steps", "10", "--episode-seconds", "8",
    "--results-json", "$run.episodes.jsonl"
)

Write-Host "Isaac log: $run.isaac.log"
Write-Host "Episode results: $run.episodes.jsonl"
# Windows PowerShell wraps redirected native stderr in non-terminating errors.
& {
    $ErrorActionPreference = "Continue"
    & $isaacPython $sim @simArgs 2>&1
} | ForEach-Object { $_.ToString() } | Tee-Object -FilePath "$run.isaac.log" -ErrorAction Stop
exit $LASTEXITCODE

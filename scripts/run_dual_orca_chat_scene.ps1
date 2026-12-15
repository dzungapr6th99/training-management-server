<#
.SYNOPSIS
Run the Gate 2 harness scene (dual_orca_pick_sim.py) live, so the Jetson frontend /chat drives the robot.

Same robot, table, cube, cameras and viewport as run_dual_orca_jetson_eval.ps1, but without the 50-episode loop:
the sim publishes joint_states and camera frames over ROS 2 and applies whatever joint_command the Jetson agent
sends. Type `reset` in this console for a new cube layout, `quit` to leave. Settings come from .env_deploy.
#>
[CmdletBinding()]
param(
    [string]$EnvFile,
    [int]$Seed = 100000,
    [int]$ImageEvery = 2
)

$ErrorActionPreference = "Stop"
$repo = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
if (-not $EnvFile) { $EnvFile = Join-Path $repo ".env_deploy" }
$settings = @{}
foreach ($line in Get-Content -LiteralPath $EnvFile) {
    if ($line -match '^\s*(#|$)') { continue }
    if ($line -notmatch '^\s*([A-Z][A-Z0-9_]*)\s*=\s*(.*?)\s*$') { throw "Expected KEY=value in $EnvFile" }
    $settings[$Matches[1]] = $Matches[2]
}

$envKeys = @(
    "ROS_DISTRO", "ROS_DOMAIN_ID", "ROS_AUTOMATIC_DISCOVERY_RANGE", "RMW_IMPLEMENTATION",
    "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "STUDIO_DUAL_EMBODIMENT"
)
foreach ($key in ($envKeys + @("ISAAC_SIM_DIR", "ROBOT_USD"))) {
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
foreach ($path in @($isaacPython, "$ros/lib", "$ros/rclpy")) {
    if (-not (Test-Path -LiteralPath $path)) { throw "Missing required path $path" }
}
foreach ($key in $envKeys) { Set-Item -LiteralPath "Env:$key" -Value $settings[$key] }
$env:PATH = "$ros/lib;$env:PATH"
$env:PYTHONPATH = "$ros/rclpy;$env:PYTHONPATH"

$sim = Join-Path $repo "apps/Training-Management-Server/scripts/dual_orca_pick_sim.py"
Write-Host "Chat scene (ROS_DOMAIN_ID=$($settings.ROS_DOMAIN_ID)). Then open the Jetson frontend /chat and send a command."
& $isaacPython $sim --chat --robot-usd $settings.ROBOT_USD --seed $Seed --control-hz 25 --image-every $ImageEvery
exit $LASTEXITCODE

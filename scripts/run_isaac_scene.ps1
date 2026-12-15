<#
.SYNOPSIS
Launch Isaac Sim with the YellowArm_Two_ORCA_ros.usda scene configured for LAN ROS 2 communication with Jetson.
#>
param(
    [int]$DomainId = 0,
    [string]$IsaacPython = "D:\Isaac\isaacsim\python.bat",
    [string]$RosDistro = "jazzy"
)

$ErrorActionPreference = "Stop"

$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$SceneScript = Join-Path $RepoRoot "apps\Robot\Robot-Agent-Monitor-Rust\deploy\yellowarm-sim\demo_scene.py"

if (-not (Test-Path $IsaacPython)) { throw "Isaac Python not found: $IsaacPython" }
if (-not (Test-Path $SceneScript)) { throw "Scene script not found: $SceneScript" }

$IsaacRoot = Split-Path (Resolve-Path -LiteralPath $IsaacPython).Path
$RosRoot = Join-Path $IsaacRoot "exts/isaacsim.ros2.core/$RosDistro"
$RosLib = Join-Path $RosRoot "lib"
if (-not (Test-Path -LiteralPath $RosLib)) { throw "Bundled ROS libraries not found: $RosLib" }
$env:ROS_DISTRO = $RosDistro
$env:PATH = "$RosLib;$env:PATH"
$env:PYTHONPATH = (Join-Path $RosRoot "rclpy") + ";" + $env:PYTHONPATH
$env:ROS_DOMAIN_ID = "$DomainId"
$env:ROS_LOCALHOST_ONLY = "0"
$env:ROS_AUTOMATIC_DISCOVERY_RANGE = "SUBNET"
$env:RMW_IMPLEMENTATION = "rmw_fastrtps_cpp"

Write-Host "Starting Isaac Sim (ROS_DOMAIN_ID=$DomainId)..."
& $IsaacPython $SceneScript
exit $LASTEXITCODE

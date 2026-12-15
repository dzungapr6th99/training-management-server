# Shop scene of dataset dual_orca_shop_v2(_head) on the U8 robot, Isaac Sim GUI, live ROS 2 peer of the Jetson agent.
# The item sizes / stand distance below are the ones the dataset was generated with (they are not the code defaults yet).
$app = Split-Path $PSScriptRoot
$isaac = $env:ISAAC_SIM_DIR
$line = Select-String -Path "$app\.env" -Pattern '^STUDIO_ISAAC_SIM_DIR=(.+)$' | Select-Object -First 1
if ($line) { $isaac = $line.Matches[0].Groups[1].Value.Trim() }
$ros = "$isaac\exts\isaacsim.ros2.core\jazzy"
$env:ROS_DISTRO = 'jazzy'; $env:RMW_IMPLEMENTATION = 'rmw_fastrtps_cpp'; $env:ROS_DOMAIN_ID = '0'
$env:PATH = "$env:PATH;$ros\lib"; $env:PYTHONPATH = "$ros\rclpy"
$env:STUDIO_DUAL_EMBODIMENT = (Resolve-Path "$app\..\..\robot-resource\yellowarm_orca_dual_u8\embodiment.yaml").Path
$env:STUDIO_HAND_SYNERGY = 'egodex_v2'; $env:STUDIO_STAND_DY = '0.14'; $env:STUDIO_SPEED = '2'
$env:STUDIO_COLA_R = '0.033'; $env:STUDIO_COLA_H = '0.122'; $env:STUDIO_COLA_M = '0.36'
$env:STUDIO_SODA_R = '0.029'; $env:STUDIO_SODA_H = '0.146'; $env:STUDIO_SODA_M = '0.36'
$env:STUDIO_CHIPS_R = '0.037'; $env:STUDIO_CHIPS_H = '0.15'; $env:STUDIO_CHIPS_M = '0.30'
$env:STUDIO_SIDE_CAN_OFF = '-0.003,0'; $env:STUDIO_TARGETS = 'cola,soda,chips'
Set-Location $PSScriptRoot
# with --agent-url: Gate 2 style measurement against the Jetson instead of the live chat scene
$mode = @(if ($args -notcontains "--agent-url") { "--chat" })
& "$isaac\python.bat" dual_orca_shop_sim.py @mode @args

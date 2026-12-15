# Shop2 reach scene (dataset shop2_reach_v1_all) on the pan-tilt U8, Isaac Sim GUI, live ROS 2 peer of the Jetson agent.
#   .\run_shop2_chat.ps1                     live scene: type the printed request in the Jetson /chat page; console: reset / quit
#   .\run_shop2_chat.ps1 --agent-url URL --agent-profile ID --agent-version V --episodes 20 --seed 100000 --results-json F
#                                            Gate 2 measurement instead of the live scene
# Scene options are the ones the dataset was recorded with (counter 1.10 m, half layout, side V grasp set down upright).
$app = Split-Path $PSScriptRoot
$isaac = $env:ISAAC_SIM_DIR
$line = Select-String -Path "$app\.env" -Pattern '^STUDIO_ISAAC_SIM_DIR=(.+)$' | Select-Object -First 1
if ($line) { $isaac = $line.Matches[0].Groups[1].Value.Trim() }
$ros = "$isaac\exts\isaacsim.ros2.core\jazzy"
$env:ROS_DISTRO = 'jazzy'; $env:RMW_IMPLEMENTATION = 'rmw_fastrtps_cpp'; $env:ROS_DOMAIN_ID = '0'
$env:ROS_LOCALHOST_ONLY = '0'; $env:ROS_AUTOMATIC_DISCOVERY_RANGE = 'SUBNET'
$env:PATH = "$env:PATH;$ros\lib"; $env:PYTHONPATH = "$ros\rclpy"
$env:STUDIO_DUAL_EMBODIMENT = (Resolve-Path "$app\..\..\robot-resource\yellowarm_orca_dual_u8_pantilt\embodiment_pan_tilt.yaml").Path
$env:SHOP2_SIDE_V = '1'; $env:SHOP2_SIDE_UPRIGHT = '1'
Set-Location $PSScriptRoot
$mode = @(if ($args -notcontains "--agent-url") { "--chat" })
& "$isaac\python.bat" shop2_sim.py --counter-top 1.10 --layout half --grasp auto @mode @args

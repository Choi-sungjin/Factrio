[CmdletBinding()]
param(
    [Parameter(Mandatory)][string]$RosSetup,
    [int]$Domain = 42,
    [switch]$ActiveVision,
    [switch]$PaperSorting,
    [string]$VirtualPort = '/tmp/astra-recycling-vopencr',
    [Parameter(Mandatory)][string]$Output
)
$ErrorActionPreference = 'Stop'
if ($Domain -lt 0 -or $Domain -gt 101) { throw 'Invalid ROS domain' }
if ($PaperSorting -and $ActiveVision) { throw 'Select one trial' }
$model = (Get-Content -Raw (Join-Path $PSScriptRoot '../config/isaac.json') | ConvertFrom-Json).model
$work = New-Item -ItemType Directory -Path (Join-Path ([IO.Path]::GetTempPath()) ([Guid]::NewGuid().ToString()))
try {
    $outputPath = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($Output)
    $bridgeArgs = @('--exec','env',"ROS_DOMAIN_ID=$Domain",'bash','-c','source "$1" && exec ros2 run recycling_robot recycling_mcp','astra',$RosSetup)
    $mcp = 'mcp_servers.recycling.args=' + (ConvertTo-Json -Compress -InputObject $bridgeArgs)
    $prompt = @'
Observe the live recycling simulator. Use the recycling MCP tools get_rgb, get_depth and get_scan once each.
Use only these sensor tools. The RGB and depth cameras have different extrinsics. Scan values are sector minima.
In Korean, describe the nearest visible item and uncertainty, and choose one next allowed robot tool with arguments.
Return JSON with evidence, uncertainty, tool, arguments. Do not claim the proposed action was executed.
'@
    $enabledTools = 'mcp_servers.recycling.enabled_tools=["get_rgb","get_depth","get_scan"]'
    if ($ActiveVision -or $PaperSorting) {
        $check = @'
set -e
source "$1"
[[ -L $2 && $(readlink -f "$2") =~ ^/dev/pts/[0-9]+$ ]]
for attempt in {1..4}; do
    if model=$(timeout 20 ros2 param get /robot_state_publisher robot_description); then break; fi
    sleep 1
done
[[ $model == *"<param name=\"opencr_usb_port\">$2</param>"* ]]
'@
        & wsl.exe --exec env "ROS_DOMAIN_ID=$Domain" bash -c $check astra $RosSetup $VirtualPort
        if ($LASTEXITCODE -ne 0) { throw "The robot description and virtual OpenCR port do not match." }
        $enabledTools = 'mcp_servers.recycling.enabled_tools=["get_robot_pose","get_rgb","get_scan","rotate","stop"]'
        $prompt = @'
Use the recycling MCP tools on the virtual robot. Observe pose, RGB and scan.
If clearance permits, choose a single yaw of +0.12 or -0.12 radians and call rotate once to change the viewing direction.
Otherwise stop. Acquire RGB and pose again. Do not retry motion.
Return Korean JSON with tool, arguments, success, before_yaw, after_yaw, evidence and uncertainty using actual results.
'@
    }
    if ($PaperSorting) {
        $enabledTools = 'mcp_servers.recycling.enabled_tools=["get_rgb","get_depth","get_grasp_alignment","get_scan","get_robot_pose","get_robot_status","get_joint_states","get_map","navigate_to","move","approach_stowed","rotate","move_arm_pitched","open_gripper","close_gripper_at","reset_arm","stop"]'
        $prompt = @'
Conduct the full paper recycling mission in Isaac using only the recycling MCP tools. Act now.
Find the low brown paper carton with RGB and depth, approach, grasp, lift, carry to the blue paper bin,
release and reobserve. No scene files or ground truth. Base coordinates x forward, y left, z up, meters.
The color camera is at (0.117,0.0325,0.0875), the depth camera at (0.117,0.0175,0.0875), looking forward.
Depth PNG 0 invalid, gray 1..255 linearly maps 0..5 m (near dark); floor follows a depth gradient.
The 2D laser is above the carton. Use RGB and depth together before and after meaningful actions.
Use small actual base movements that preserve a safe standoff for the arm, plus correction with the arm.
End effector limits in meters: planar radius 0.42, z between 0.025 and 0.48.
Limit individual move to .20 m, rotate to .6 rad, relative arm displacement to .05 m.
Use get_grasp_alignment on the visible carton in the DEPTH image (normalized fractions, first try
zero offsets); confirm metric surface height, depth discontinuity and RGB identity. Target a slightly
off-center approach so the arm clears the D435. Prefer a RIGHT base turn so the carton appears on
the LEFT of the image (the D435 is mounted left of center). Choose a viewpoint with the carton to one side
while visible. Keep the arm retracted during base repositioning. Open the gripper, use move_arm_pitched
for a raised pregrasp and for descending. Approach from ABOVE with pitch about 1.05 rad (60 degrees
downward). At a low grasp, keep the wrist above and away from the fixed camera. Keep a visible near
carton corner for the last probe, gripping in the upper third if its base is obscured. Use pitch
around 0.9-1.15 when feasible; shallower pitches can put link4/5 against the camera. Choose a raised
pregrasp over the carton before descending instead of extending the wrist along the optical axis.
For the final pickup approach, FIRST reset_arm, turn to an oblique viewpoint (~0.15-0.25 radians
from head-on to keep the carton visible on the side), then use approach_stowed in <=0.04 m steps.
Use fresh RGB-D surface probes until the observed front surface is around x=0.21-0.225 m in base;
this standoff allows fingertip correction and a useful range of pitches. Stop forward motion if the
depth guard trips. Correct the final few mm with the pitched arm, iterating actual tip measurements.
The shoulder is at (-0.080,0,0.1775) with only 0.380 m total link length. If unreachable, adjust base
standoff or angle, or choose a visible upper side-grasp band. Use a pad overlap on the carton.
After each arm step reacquire both images, probe the visible carton surface and use the reported
center minus measured tip vector to correct the preceding command. Feedback includes actual tip
position; a commanded XYZ can differ. If the jaw obscures the target, retract and choose another
viewpoint. Just before closing, identify the visible carton again in both frames, use a surface-to-
grasp-center offset based on its faces. Pinch across the middle of the box, not just the front lip.
Probe the face/edges to infer its extent; aim near the center across the pads and for up to 6 mm
residual error if feasible. Then use close_gripper_at on that same feature. Never probe
the jaw or floor as a substitute and never invent offsets to force a close. After closing lift and
inspect. Under load NEVER use reset_arm; it changes wrist pitch and can drop the carton.
Lift in 15-30 mm increments with move_arm_pitched, keeping pitch and jaw orientation unchanged.
For transit keep the raised grasp steady and use get_robot_status to check the measured gripper
slide against its post-close reference. Check after EVERY lift or transit step. If feedback shows
the jaw closed empty, return to the last visual observation and recover. The blue bin can be localized
by RGB-D probing its visible surfaces with get_grasp_alignment (use surface_m, zero offsets).
Use odometry and small, safe navigation steps to an approach point. Visually verify the blue opening
and release above its interior. If base motion stops
on near-field clearance, observe and try a stationary arm approach if the arm can reach without collision.
If physically feasible, adapt and retry up to three materially different grasps. Do not bypass safety,
invent scene coordinates, or count controller success as a grasp. If the lift remains unverified and the
carton is still visible on the floor, stay there and stop. If held, locate the blue bin visually and complete
the drop. Finish by calling stop. Return a JSON object with tool, evidence in Korean, steps, failures and outcome.
'@
    }
    & codex exec --ignore-user-config --ephemeral --skip-git-repo-check -C $work.FullName -s read-only -m $model `
      -c 'mcp_servers.recycling.command="wsl.exe"' -c $mcp `
      -c $enabledTools `
      -c 'mcp_servers.recycling.default_tools_approval_mode="approve"' -o $outputPath -- $prompt
    if ($LASTEXITCODE -ne 0) { throw "Astra inference exited $LASTEXITCODE" }
    $answer = Get-Content -Raw -LiteralPath $outputPath | ConvertFrom-Json
    if (!$answer.tool -or !$answer.evidence) { throw 'Missing test decision or evidence' }
} finally {
    if ((Get-ChildItem -Force -LiteralPath $work.FullName | Measure-Object).Count -eq 0) {
        Remove-Item -LiteralPath $work.FullName
    }
}

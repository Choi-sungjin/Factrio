"""PC/Laptop-side unified launch for Factrio real robot (distinct from robot.launch.py on the Pi).

Starts the full off-board PC perception, navigation, and visualization stack:
  1. factrio_camera rtsp_client (D435 RGB + 16-bit Depth + 3rd-floor Pi RGB over RTSP TCP :8554)
  2. isaac_ros_apriltag GPU detector (wrist D435 + 3rd-floor Pi cameras)
  3. factrio_navigation (map_server + AMCL + MPPI + TrashMarkLayer + collision_monitor)
  4. foxglove_bridge WebSocket server (:8766)

Usage:
  ros2 launch factrio_bringup pc.launch.py pi_ip:=10.2.151.1
"""
from pathlib import Path

from ament_index_python.packages import PackageNotFoundError, get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, LogInfo, OpaqueFunction
from launch.launch_description_sources import AnyLaunchDescriptionSource, PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def _pkg_share(name: str) -> Path | None:
    try:
        return Path(get_package_share_directory(name))
    except PackageNotFoundError:
        return None


def _start(context):
    def arg(name: str) -> str:
        return LaunchConfiguration(name).perform(context)

    pi_ip = arg('pi_ip')
    rtsp_port = arg('rtsp_port')
    use_sim_time = arg('use_sim_time')
    use_sim_bool = use_sim_time.lower() == 'true'
    actions = [
        LogInfo(msg=f'[factrio_pc.launch] pi_ip={pi_ip}:{rtsp_port} nav2={arg("enable_nav2")} apriltag={arg("enable_apriltag")} foxglove={arg("enable_foxglove")}'),
    ]

    # 1. RTSP camera client (D435 RGB + Depth + 3rd-floor Pi RGB)
    if arg('enable_rtsp').lower() == 'true':
        actions.append(
            Node(
                package='factrio_camera',
                executable='rtsp_client',
                name='rtsp_client',
                output='screen',
                parameters=[{
                    'use_sim_time': use_sim_bool,
                    'd435_rgb_url': f'rtsp://{pi_ip}:{rtsp_port}/d435/rgb',
                    'd435_depth_url': f'rtsp://{pi_ip}:{rtsp_port}/d435/depth',
                    'pi_rgb_url': f'rtsp://{pi_ip}:{rtsp_port}/pi/rgb',
                    'pi_depth_url': '',
                    'transport': 'tcp',
                    'latency_ms': 20,
                    'fps': 30,
                }],
            )
        )
    else:
        # Zero-RTSP direct ROS 2 CompressedImage (JPEG + lossless zlib depth) -> local raw Image (< 1 ms decode)
        actions.append(
            Node(
                package='factrio_mcp',
                executable='ros2_cam_decompress',
                name='ros2_cam_decompress',
                output='screen',
                parameters=[{'use_sim_time': use_sim_bool}],
            )
        )

    # 2. Isaac ROS GPU AprilTag detector (wrist + Pi)
    if arg('enable_apriltag').lower() == 'true':
        bringup_share = _pkg_share('factrio_bringup')
        if _pkg_share('isaac_ros_apriltag') is not None and bringup_share is not None:
            actions.append(
                IncludeLaunchDescription(
                    PythonLaunchDescriptionSource(str(bringup_share / 'launch' / 'isaac_apriltag.launch.py')),
                    launch_arguments={
                        'tag_size': arg('tag_size'),
                        'use_sim_time': use_sim_time,
                    }.items(),
                )
            )
        else:
            actions.append(LogInfo(msg='[factrio_pc.launch] WARN: isaac_ros_apriltag not installed; skipping GPU AprilTag node'))

    # 3. Factrio Nav2 stack (map_server + AMCL + MPPI + TrashMarkLayer + collision_monitor)
    if arg('enable_nav2').lower() == 'true':
        nav_share = _pkg_share('factrio_navigation')
        if nav_share is not None:
            map_path = arg('map') or str(nav_share / 'maps' / 'project3_arena_real.yaml')
            actions.append(
                IncludeLaunchDescription(
                    AnyLaunchDescriptionSource(str(nav_share / 'launch' / 'navigation.launch.xml')),
                    launch_arguments={
                        'map': map_path,
                        'use_sim_time': use_sim_time,
                    }.items(),
                )
            )
        else:
            actions.append(LogInfo(msg='[factrio_pc.launch] WARN: factrio_navigation not built; skipping Nav2'))

    # 4. Foxglove Bridge (:8766)
    if arg('enable_foxglove').lower() == 'true' and _pkg_share('foxglove_bridge') is not None:
        actions.append(
            Node(
                package='foxglove_bridge',
                executable='foxglove_bridge',
                name='foxglove_bridge',
                output='screen',
                parameters=[{
                    'use_sim_time': use_sim_bool,
                    'port': int(arg('foxglove_port')),
                    'address': '0.0.0.0',
                    'send_buffer_limit': 50000000,
                    'use_compression': True,
                    'max_qos_depth': 50,
                }],
            )
        )

    # 5. Static TF fallback for Pi 3rd-floor camera (Pi URDF lacks pi_camera_optical_frame)
    actions.append(
        Node(
            package='tf2_ros',
            executable='static_transform_publisher',
            name='pi_camera_optical_static_tf',
            arguments=[
                '--x', '0.076', '--y', '0.0', '--z', '0.103',
                '--roll', '-1.5707963', '--pitch', '0.0', '--yaw', '-1.5707963',
                '--frame-id', 'base_footprint',
                '--child-frame-id', 'pi_camera_optical_frame',
            ],
            output='screen',
        )
    )

    return actions


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument('pi_ip', default_value='10.2.151.1', description='Raspberry Pi IP address for RTSP streams'),
        DeclareLaunchArgument('rtsp_port', default_value='8554', description='Pi rtsp_server port'),
        DeclareLaunchArgument('map', default_value='', description='Absolute path to Nav2 map yaml (default: project3_arena_real.yaml)'),
        DeclareLaunchArgument('tag_size', default_value='0.06', description='AprilTag physical edge length in meters'),
        DeclareLaunchArgument('foxglove_port', default_value='8766', description='Foxglove bridge WebSocket port'),
        DeclareLaunchArgument('enable_rtsp', default_value='false', choices=['true', 'false']),
        DeclareLaunchArgument('enable_apriltag', default_value='true', choices=['true', 'false']),
        DeclareLaunchArgument('enable_nav2', default_value='true', choices=['true', 'false']),
        DeclareLaunchArgument('enable_foxglove', default_value='true', choices=['true', 'false']),
        DeclareLaunchArgument('use_sim_time', default_value='false', choices=['true', 'false']),
        OpaqueFunction(function=_start),
    ])

"""Raspberry Pi hardware bringup: OpenCR controllers + LDS-03 LiDAR + D435 + Pi cam + 50Hz e-stop."""
from pathlib import Path

import xacro
from ament_index_python.packages import get_package_share_directory as share
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def start(context):
    def arg(name):
        return LaunchConfiguration(name).perform(context)

    description = Path(share('turtlebot3_manipulation_description'))
    model = xacro.process_file(str(description / 'urdf/turtlebot3_manipulation.urdf.xacro'), mappings={
        'use_sim': 'false',
        'use_fake_hardware': 'false',
        'opencr_port': arg('opencr_port'),
        'camera_mount_xyz': arg('camera_mount_xyz'),
        'camera_mount_rpy': arg('camera_mount_rpy'),
    }).toxml()
    config = str(Path(share('turtlebot3_manipulation_bringup')) / 'config/hardware_controller_manager.yaml')
    controllers = [
        'joint_state_broadcaster',
        'diff_drive_controller',
        'arm_controller',
        'gripper_controller',
        'imu_broadcaster',
    ]
    nodes = [
        Node(package='robot_state_publisher', executable='robot_state_publisher',
             parameters=[{'use_sim_time': False, 'robot_description': ParameterValue(model, value_type=str)}]),
        Node(package='controller_manager', executable='ros2_control_node',
             parameters=[{'use_sim_time': False}, config]),
        Node(package='coin_d4_driver', executable='single_coin_d4_node',
             parameters=[str(Path(share('coin_d4_driver')) / 'params/single_lidar_node.yaml'),
                         {'port': arg('lidar_port'), 'frame_id': 'base_scan'}]),
        Node(package='factrio_d435_bridge', executable='factrio_d435_bridge_node', output='screen'),
        Node(package='factrio_pi_bringup', executable='pi_cam_bridge', output='screen'),
        Node(package='factrio_pi_bringup', executable='ros2_cam_compress', output='screen'),
        Node(package='controller_manager', executable='spawner',
             arguments=[*controllers, '--param-file', config, '--activate-as-group',
                        '--service-call-timeout', '30', '--switch-timeout', '120',
                        '--controller-ros-args',
                        '-r /diff_drive_controller/cmd_vel:=/cmd_vel '
                        '-r /diff_drive_controller/odom:=/odom '
                        '-r /imu_broadcaster/imu:=/imu']),
    ]
    if arg('enable_estop').lower() in ('true', '1', 'yes'):
        nodes.append(
            Node(package='factrio_pi_bringup', executable='pi_lidar_estop', output='screen')
        )
    return nodes


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument('opencr_port', default_value='/dev/ttyACM0'),
        DeclareLaunchArgument('lidar_port', default_value='/dev/ttyUSB0'),
        DeclareLaunchArgument('camera_mount_xyz', default_value='0.03254423 0 0.05809733'),
        DeclareLaunchArgument('camera_mount_rpy', default_value='0 0.523598776 0'),
        DeclareLaunchArgument('enable_estop', default_value='true'),
        OpaqueFunction(function=start),
    ])

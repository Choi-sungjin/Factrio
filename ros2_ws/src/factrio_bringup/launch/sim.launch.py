"""Isaac Sim ROS 2 bringup: robot_state_publisher + topic_based ros2_control + PC stack (Nav2 + AprilTag + Foxglove)."""
from pathlib import Path

import xacro
from ament_index_python.packages import get_package_share_directory as share
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, OpaqueFunction
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def start(context):
    def arg(name):
        return LaunchConfiguration(name).perform(context)

    description = Path(share('factrio_description'))
    model = xacro.process_file(str(description / 'urdf/turtlebot3_manipulation.urdf.xacro'), mappings={
        'use_sim': 'true',
        'use_fake_hardware': 'false',
        'camera_mount_xyz': arg('camera_mount_xyz'),
        'camera_mount_rpy': arg('camera_mount_rpy'),
    }).toxml()

    bringup_share = Path(share('factrio_bringup'))
    config = str(bringup_share / 'config/hardware_controller_manager.yaml')
    controllers = [
        'joint_state_broadcaster',
        'diff_drive_controller',
        'arm_controller',
        'gripper_controller',
    ]

    map_path = arg('map') or str(Path(share('factrio_navigation')) / 'maps/project3_arena_single_sim.yaml')

    return [
        Node(package='robot_state_publisher', executable='robot_state_publisher',
             parameters=[{'use_sim_time': True, 'robot_description': ParameterValue(model, value_type=str)}]),
        Node(package='controller_manager', executable='ros2_control_node',
             parameters=[{'use_sim_time': True}, config]),
        Node(package='controller_manager', executable='spawner',
             arguments=[*controllers, '--param-file', config, '--activate-as-group',
                        '--service-call-timeout', '30', '--switch-timeout', '120',
                        '--controller-ros-args',
                        '-r /diff_drive_controller/cmd_vel:=/cmd_vel '
                        '-r /diff_drive_controller/odom:=/odom']),
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(str(bringup_share / 'launch/pc.launch.py')),
            launch_arguments={
                'use_sim_time': 'true',
                'map': map_path,
                'init_x': '0.439',
                'init_y': '-0.639',
                'init_yaw_deg': '90.0',
                'enable_apriltag': arg('enable_apriltag'),
                'enable_nav2': arg('enable_nav2'),
                'enable_foxglove': arg('enable_foxglove'),
            }.items(),
        ),
    ]


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument('map', default_value=''),
        DeclareLaunchArgument('camera_mount_xyz', default_value='0.03254423 0 0.05809733'),
        DeclareLaunchArgument('camera_mount_rpy', default_value='0 0.523598776 0'),
        DeclareLaunchArgument('enable_apriltag', default_value='true'),
        DeclareLaunchArgument('enable_nav2', default_value='true'),
        DeclareLaunchArgument('enable_foxglove', default_value='true'),
        OpaqueFunction(function=start),
    ])

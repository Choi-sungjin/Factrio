"""Factrio robot bringup (the only robot launch; replaces waffle_mpx robot.launch.py on the robot):
  - robot model: factrio_description URDF (no sync into waffle_mpx needed)
  - base: factrio_base_controller/GyroDiffDriveController (config/robot_controllers.yaml), odometry
    rotation from the OpenCR gyro; topics as before: /cmd_vel, /odom, /imu, odom -> base_footprint TF
  - approach_controller:=true: factrio_navigation approach_controller_node (ApproachPoint, closed loop on
    /odom on the robot) for the mission's fine approach / start-pose alignment
  - rgbd_relay:=true (hardware): factrio_perception rgbd_relay_node -> /rgbd/frame (5 Hz) for the PC
  - body_cam:=true (hardware): factrio_perception body_cam_node -> /body_cam/image_raw/compressed (body Pi camera)
Started by `sbr` (PC, over SSH), `br` and scripts/robot_bringup.sh (on the robot).

  ros2 launch factrio_bringup robot.launch.py mode:=hardware color_profile:=424,240,15 depth_profile:=424,240,15
"""
import tempfile
from pathlib import Path

import xacro
import yaml
from ament_index_python.packages import get_package_share_directory as share
from launch import LaunchDescription
from launch.actions import (DeclareLaunchArgument, ExecuteProcess, IncludeLaunchDescription, LogInfo,
                            OpaqueFunction, RegisterEventHandler)
from launch.event_handlers import OnProcessExit
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue

HOME = [0.0, -1.05, 1.05, 0.0]  # joint1-4 rad, the start pose ROBOTIS turtlebot3_manipulation_hardware commands
HOME_SECONDS = 4


def controller_config(mode):
    """Path of the controller_manager yaml for this run."""
    path = Path(share('factrio_bringup')) / 'config/robot_controllers.yaml'
    if mode == 'hardware':
        return str(path)
    # mock / isaac: the ros2_control system has no IMU sensor -> wheel-only rotation
    cfg = yaml.safe_load(path.read_text())
    cfg['diff_drive_controller']['ros__parameters']['imu_sensor_name'] = ''
    out = tempfile.NamedTemporaryFile('w', prefix='factrio_controllers_', suffix='.yaml', delete=False)
    yaml.safe_dump(cfg, out)
    out.close()
    return out.name


def start(context):
    def arg(name):
        return LaunchConfiguration(name).perform(context)

    mode = arg('mode')
    simulated = mode == 'isaac'
    # Robot model = Factrio's own URDF (factrio_description); waffle_mpx only provides the drivers
    # (turtlebot3_manipulation_hardware ros2_control plugin, dynamixel_sdk, coin_d4_driver).
    description = Path(share('factrio_description'))
    model = xacro.process_file(str(description / 'urdf/turtlebot3_manipulation.urdf.xacro'), mappings={
        'use_sim': str(simulated).lower(),
        'use_fake_hardware': str(mode == 'mock').lower(),
        'opencr_port': arg('opencr_port'),
        'camera_mount_xyz': arg('camera_mount_xyz'),
        'camera_mount_rpy': arg('camera_mount_rpy'),
        # 12-08: 안 넘기면 다른 로봇(PA34) 실측 한계 분기가 쓰여 joint3 하한이 -1.55로 좁았다(pa18 실측 -2.0417)
        'pa18_arm': arg('pa18_arm'),
    }).toxml()
    clock = {'use_sim_time': simulated}
    config = controller_config(mode)
    controllers = ['joint_state_broadcaster', 'diff_drive_controller', 'arm_controller', 'gripper_controller']
    nodes = [
        LogInfo(msg=f'[factrio_bringup] mode={mode} config={config}'),
        Node(package='robot_state_publisher', executable='robot_state_publisher',
             parameters=[clock, {'robot_description': ParameterValue(model, value_type=str)}]),
        Node(package='controller_manager', executable='ros2_control_node', parameters=[clock, config]),
    ]
    if mode == 'hardware':
        controllers.append('imu_broadcaster')
        nodes.extend([
            Node(package='coin_d4_driver', executable='single_coin_d4_node',
                 parameters=[str(Path(share('coin_d4_driver')) / 'params/single_lidar_node.yaml'),
                             {'port': arg('lidar_port'), 'frame_id': 'base_scan'}]),
            IncludeLaunchDescription(PythonLaunchDescriptionSource(
                str(Path(share('realsense2_camera')) / 'launch/rs_launch.py')), launch_arguments={
                    'camera_namespace': '', 'camera_name': 'camera', 'align_depth.enable': 'true', 'enable_sync': 'true',
                    'config_file': str(Path(share('factrio_bringup'))/'config/d435_stereo.yaml') if arg('stereo').lower()=='true' else "''",
                    'enable_infra1': arg('stereo'), 'enable_infra2': arg('stereo'),
                    'depth_module.infra_profile': arg('depth_profile'),
                    'depth_module.depth_profile': arg('depth_profile'), 'rgb_camera.color_profile': arg('color_profile'),
                }.items()),
        ])
    if mode == 'hardware' and arg('body_cam') == 'true':
        # 차체 Pi 카메라(바퀴 위 앞): 잡기 전에는 손목 D435와 같이, 잡은 뒤에는 이것만으로 수거함·통로를 본다
        nodes.append(Node(package='factrio_perception', executable='body_cam_node', output='screen'))
    if mode == 'hardware' and arg('rgbd_relay') == 'true':
        nodes.append(Node(package='factrio_perception', executable='rgbd_relay_node',
                          parameters=[{'rate_hz': 5.0}], output='screen'))
    if arg('pi_cam_relay') == 'true':
        nodes.append(Node(package='factrio_perception', executable='pi_camera_relay_node',
                          parameters=[clock, {'rate_hz': 3.0}], output='screen'))
    if arg('approach_controller') == 'true':
        nodes.append(Node(package='factrio_navigation', executable='approach_controller_node',
                          parameters=[clock, {'max_angular': 0.4}], output='screen'))
    spawner = Node(package='controller_manager', executable='spawner',
                   arguments=[*controllers, '--param-file', config, '--activate-as-group', '--switch-timeout', '120',
                              '--controller-ros-args',
                              '-r /diff_drive_controller/cmd_vel:=/cmd_vel -r /diff_drive_controller/odom:=/odom -r /imu_broadcaster/imu:=/imu'])
    nodes.append(spawner)
    if mode == 'hardware':
        # own spawner: a battery broadcaster that fails to load must not hold back the arm / base group
        nodes.append(Node(package='controller_manager', executable='spawner',
                          arguments=['battery_broadcaster', '--param-file', config, '--switch-timeout', '120']))
    home = arg('home')
    if home == 'true' or (home == 'auto' and mode == 'hardware'):
        # Move the arm to the HOME pose once the controllers are active.
        trajectory = ("{joint_names: [joint1, joint2, joint3, joint4], points: [{positions: ["
                      + ', '.join(str(p) for p in HOME) + f"], time_from_start: {{sec: {HOME_SECONDS}}}}}]}}")
        nodes.append(RegisterEventHandler(OnProcessExit(target_action=spawner, on_exit=[ExecuteProcess(
            cmd=['ros2', 'topic', 'pub', '--once', '-w', '1', '--max-wait-time-secs', '30',
                 '/arm_controller/joint_trajectory', 'trajectory_msgs/msg/JointTrajectory', trajectory],
            output='screen')])))
    return nodes


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument('mode', default_value='hardware', choices=['hardware', 'mock', 'isaac']),
        DeclareLaunchArgument('approach_controller', default_value='true', choices=['true', 'false']),
        DeclareLaunchArgument('pa18_arm', default_value='true', choices=['true', 'false'],
                              description='Use PA18-measured arm joint limits and standby poses (arm_positions.xacro)'),
        DeclareLaunchArgument('body_cam', default_value='true', choices=['true', 'false'],
                              description='Body Pi camera -> /body_cam/image_raw/compressed (hardware only)'),
        DeclareLaunchArgument('rgbd_relay', default_value='true', choices=['true', 'false'],
                              description='RGB-D relay to /rgbd/frame for the PC (hardware only)'),
        DeclareLaunchArgument('pi_cam_relay', default_value='true', choices=['true', 'false'],
                              description='Front RPi Camera V2 + AprilTag 3D pose relay (/pi_cam/compressed, /pi_cam/bin_tag_pose); '
                                          'the sensor streams only while a /pi_cam topic has a subscriber'),
        DeclareLaunchArgument('stereo', default_value='false'),
        DeclareLaunchArgument('opencr_port', default_value='/dev/ttyACM0'),
        DeclareLaunchArgument('lidar_port', default_value='/dev/ttyUSB0'),
        DeclareLaunchArgument('camera_mount_xyz', default_value='0.1061547 0 0.065'),
        DeclareLaunchArgument('camera_mount_rpy', default_value='0 0 0'),
        DeclareLaunchArgument('color_profile', default_value='640,480,30', description='D435 color width,height,fps'),
        DeclareLaunchArgument('depth_profile', default_value='640,480,30',
                              description='D435 depth width,height,fps; 424,240,30 measures closer objects'),
        DeclareLaunchArgument('home', default_value='auto', choices=['auto', 'true', 'false'],
                              description='Move the arm to the home pose after startup; auto does this only on hardware'),
        OpaqueFunction(function=start),
    ])

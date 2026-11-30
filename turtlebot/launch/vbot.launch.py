"""ROS side for the virtual OpenCR: the real-robot path of robot.launch.py mode:=hardware (same URDF, plugin,
controllers, wall clock), only the port changes and the LiDAR / D435 drivers stay off.

  ros2 launch launch/vbot.launch.py                       # port /tmp/vopencr
  ros2 launch launch/vbot.launch.py opencr_port:=/dev/ttyACM0   # the same launch on the real board
"""
from pathlib import Path
from xml.etree import ElementTree as ET

import xacro
from ament_index_python.packages import get_package_prefix, get_package_share_directory as share
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def start(context):
    port = LaunchConfiguration('opencr_port').perform(context)
    sim_clock = LaunchConfiguration('use_sim_time').perform(context).lower() == 'true'
    model = xacro.process_file(
        str(Path(share('turtlebot3_manipulation_description')) / 'urdf/turtlebot3_manipulation.urdf.xacro'),
        mappings={'use_sim': 'false', 'use_fake_hardware': 'false', 'opencr_port': port}).toxml()
    # Hardware-mode xacro delegates optical TF to the USB camera driver.
    # In Isaac the camera poses come from the checked-in nominal robot model.
    if LaunchConfiguration('isaac_camera_tf').perform(context).lower() == 'true':
        robot = ET.fromstring(model)
        reference = ET.parse(Path(__file__).resolve().parents[1] / 'model/waffle.urdf')
        links = {link.get('name') for link in robot.findall('link')}
        for joint in reference.findall('joint'):
            child = joint.find('child').get('link')
            if child.startswith('camera_') and child not in links and joint.get('type') == 'fixed':
                robot.append(reference.find(f"link[@name='{child}']"))
                robot.append(joint)
                links.add(child)
        model = ET.tostring(robot, encoding='unicode')
    config = str(Path(share('turtlebot3_manipulation_bringup')) / 'config/hardware_controller_manager.yaml')
    controller_env = {}
    if sim_clock and Path(port).resolve().parent == Path('/dev/pts'):
        clock = Path(get_package_prefix('recycling_robot')) / 'lib/recycling_robot/libisaac_pty_clock.so'
        if clock.is_file():
            controller_env['LD_PRELOAD'] = str(clock)
    return [
        Node(package='robot_state_publisher', executable='robot_state_publisher',
             parameters=[{'robot_description': ParameterValue(model, value_type=str), 'use_sim_time': sim_clock}]),
        Node(package='controller_manager', executable='ros2_control_node', additional_env=controller_env,
             parameters=[config, {'use_sim_time': sim_clock}]),
        Node(package='controller_manager', executable='spawner',
             arguments=['joint_state_broadcaster', 'diff_drive_controller', 'arm_controller', 'gripper_controller',
                        'imu_broadcaster', '--param-file', config, '--activate-as-group', '--switch-timeout', '120',
                        '--controller-ros-args',
                        '-r /diff_drive_controller/cmd_vel:=/cmd_vel -r /diff_drive_controller/odom:=/odom'
                        ' -r /imu_broadcaster/imu:=/imu']),
    ]


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument('opencr_port', default_value='/tmp/vopencr'),
        DeclareLaunchArgument('isaac_camera_tf', default_value='false'),
        DeclareLaunchArgument('use_sim_time', default_value='false'),
        OpaqueFunction(function=start),
    ])

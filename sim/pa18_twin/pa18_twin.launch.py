"""PC 디지털 트윈: Isaac 경기장(run_isaac_arena.sh)이 내는 /isaac/* 에 pa18과 같은 ros2_control·TF를 붙인다.
pa18 브링업(robot.launch.py mode:=hardware)과 같은 제어기(joint_state_broadcaster, diff_drive_controller, arm_controller,
gripper_controller)와 같은 토픽 이름(/cmd_vel, /odom, /joint_states, /arm_controller/joint_trajectory ...)을 쓴다.
URDF는 factrio_description(use_sim:=true, project3 손목 D435)을 뽑은 것: ~/waffle_mpx/simulation/factrio_dev/factrio.urdf
  ros2 launch sim/pa18_twin/pa18_twin.launch.py   (ROS_DOMAIN_ID=43, ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST)
"""
from pathlib import Path

from ament_index_python.packages import get_package_share_directory as share
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def start(context):
    urdf = Path(LaunchConfiguration('urdf').perform(context)).expanduser()
    model = urdf.read_text()
    clock = {'use_sim_time': True}
    config = str(Path(share('turtlebot3_manipulation_bringup')) / 'config/hardware_controller_manager.yaml')
    controllers = ['joint_state_broadcaster', 'diff_drive_controller', 'arm_controller', 'gripper_controller']
    return [
        Node(package='robot_state_publisher', executable='robot_state_publisher',
             parameters=[clock, {'robot_description': ParameterValue(model, value_type=str)}]),
        Node(package='controller_manager', executable='ros2_control_node', parameters=[clock, config]),
        Node(package='controller_manager', executable='spawner',
             arguments=[*controllers, '--param-file', config, '--activate-as-group', '--switch-timeout', '120',
                        '--controller-ros-args',
                        '-r /diff_drive_controller/cmd_vel:=/cmd_vel -r /diff_drive_controller/odom:=/odom']),
    ]


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument('urdf', default_value=str(Path.home() / 'waffle_mpx/simulation/factrio_dev/factrio.urdf')),
        OpaqueFunction(function=start),
    ])

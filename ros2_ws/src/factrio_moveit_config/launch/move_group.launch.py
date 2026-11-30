# MoveIt move_group (+ RViz) on the PC for the real robot.
# Python launch is an exception to the XML rule: MoveItConfigsBuilder is Python-only.
# Trajectories go to the robot's arm_controller / gripper_controller (FollowJointTrajectory),
# so the robot executes them locally; Wi-Fi only carries the goal and feedback.
import os
from pathlib import Path

from ament_index_python.packages import get_package_prefix, get_package_share_directory as share
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from moveit_configs_utils import MoveItConfigsBuilder


def start(context):
    config = (MoveItConfigsBuilder('turtlebot3_manipulation', package_name='factrio_moveit_config')
              .robot_description(file_path=Path(share('factrio_description')) /
                                 'urdf/turtlebot3_manipulation.urdf.xacro')
              .robot_description_semantic(file_path='config/turtlebot3_manipulation.srdf')
              .planning_pipelines(pipelines=['ompl'])
              .to_moveit_configs().to_dict())
    # Our URDF (factrio_description) is used directly: its meshes resolve on the PC, so the arm has
    # collision geometry. The camera mount matches the robot launch default (0.1061547 0 0.065).
    config['use_sim_time'] = LaunchConfiguration('use_sim_time')
    config['publish_robot_description_semantic'] = True
    # /joint_states arrives over Wi-Fi; allow a little slack between the start state and the trajectory.
    config['trajectory_execution.allowed_start_tolerance'] = 0.05
    config['trajectory_execution.allowed_execution_duration_scaling'] = 2.0

    rviz = Path(share('factrio_moveit_config')) / 'config/moveit.rviz'
    # MoveIt keeps controller callbacks during shutdown; keep the plugin loaded until rclcpp is done.
    plugin = Path(get_package_prefix('moveit_simple_controller_manager')) / 'lib/libmoveit_simple_controller_manager.so'
    preload = os.pathsep.join(filter(None, (str(plugin), os.environ.get('LD_PRELOAD'))))
    return [
        Node(package='moveit_ros_move_group', executable='move_group', output='screen',
             parameters=[config], additional_env={'LD_PRELOAD': preload}),
        Node(package='rviz2', executable='rviz2', parameters=[config], arguments=['-d', str(rviz)],
             condition=IfCondition(LaunchConfiguration('rviz'))),
    ]


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument('use_sim_time', default_value='false'),
        DeclareLaunchArgument('rviz', default_value='true'),
        OpaqueFunction(function=start),
    ])

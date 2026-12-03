from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import (
    Command,
    FindExecutable,
    LaunchConfiguration,
    PathJoinSubstitution,
)
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
from launch_ros.substitutions import FindPackageShare

# (name, default, description)
ARGUMENTS = [
    ('pa18_arm', 'false',
     'Use PA18 arm limits and standby poses for hardware or mock'),
    ('prefix', '', 'Prefix of joint and link names'),
    ('use_sim', 'false', 'Use simulation ros2_control hardware'),
    ('use_fake_hardware', 'false', 'Use mock ros2_control hardware'),
    ('fake_sensor_commands', 'false', 'Enable mock sensor commands'),
    ('opencr_port', '/dev/ttyACM0', 'OpenCR USB port'),
    ('project3_cameras', 'true',
     'Mount D435 on wrist (link5) and inverted RPi Camera V2 under Deck 3'),
    ('wrist_bracket_mass', '0.010',
     'Measured mass (kg) of 3D-printed wrist bracket'),
    ('pi_camera_driver_flip_180', 'true',
     'Set true if RPi camera driver flips image 180 deg in software'),
]


def generate_launch_description():
    declared_arguments = [
        DeclareLaunchArgument(name, default_value=default, description=description)
        for name, default, description in ARGUMENTS
    ]

    xacro_command = [
        FindExecutable(name='xacro'),
        ' ',
        PathJoinSubstitution([
            FindPackageShare('factrio_description'),
            'urdf',
            'turtlebot3_manipulation.urdf.xacro',
        ]),
    ]
    for name, _, _ in ARGUMENTS:
        xacro_command += [' ', name, ':=', LaunchConfiguration(name)]

    robot_description = ParameterValue(Command(xacro_command), value_type=str)

    robot_state_publisher = Node(
        package='robot_state_publisher',
        executable='robot_state_publisher',
        output='screen',
        parameters=[{'robot_description': robot_description}],
    )

    return LaunchDescription(declared_arguments + [robot_state_publisher])

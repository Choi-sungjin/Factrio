from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, GroupAction, IncludeLaunchDescription
from launch.conditions import IfCondition, UnlessCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node, SetParameter
from launch_ros.substitutions import FindPackageShare

# PA18 standby pose used as joint_state_publisher zeros: (joint, zero)
PA18_ZEROS = [
    ('joint1', -0.002014),
    ('joint2', -2.054),
    ('joint3', 1.502186),
    ('joint4', 0.65),
]


def generate_launch_description():
    pa18_arm = LaunchConfiguration('pa18_arm')
    prefix = LaunchConfiguration('prefix')
    use_gui = LaunchConfiguration('use_gui')

    declared_arguments = [
        DeclareLaunchArgument(
            'pa18_arm', default_value='false',
            description='Use PA18 arm limits and standby poses for hardware or mock'),
        DeclareLaunchArgument(
            'prefix', default_value='',
            description='Prefix of joint and link names'),
        DeclareLaunchArgument(
            'use_gui', default_value='true',
            description='Launch joint_state_publisher_gui'),
    ]

    package_share = FindPackageShare('factrio_description')

    robot_state_publisher = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            PathJoinSubstitution([package_share, 'launch', 'robot_state_publisher.launch.py'])),
        launch_arguments={
            'prefix': prefix,
            'pa18_arm': pa18_arm,
            'use_fake_hardware': 'true',
        }.items(),
    )

    # The preview publishes its own joint states. Model the supported wrist here.
    # GroupAction is scoped, so the zeros only apply to the joint state publishers.
    joint_state_publishers = GroupAction([
        *[
            SetParameter(
                name=['zeros.', prefix, joint],
                value=zero,
                condition=IfCondition(pa18_arm),
            )
            for joint, zero in PA18_ZEROS
        ],
        Node(
            package='joint_state_publisher_gui',
            executable='joint_state_publisher_gui',
            condition=IfCondition(use_gui),
        ),
        Node(
            package='joint_state_publisher',
            executable='joint_state_publisher',
            condition=UnlessCondition(use_gui),
        ),
    ])

    rviz = Node(
        package='rviz2',
        executable='rviz2',
        output='screen',
        arguments=['-d', PathJoinSubstitution([package_share, 'rviz', 'model.rviz'])],
    )

    return LaunchDescription(declared_arguments + [
        robot_state_publisher,
        joint_state_publishers,
        rviz,
    ])

"""Launch GPU-accelerated isaac_ros_apriltag for both wrist D435 and 3rd-floor Pi cameras."""
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import ComposableNodeContainer
from launch_ros.descriptions import ComposableNode


def generate_launch_description():
    tag_size = LaunchConfiguration('tag_size')
    tag_family = LaunchConfiguration('tag_family')
    use_sim_time = LaunchConfiguration('use_sim_time')

    container = ComposableNodeContainer(
        name='apriltag_container',
        namespace='',
        package='rclcpp_components',
        executable='component_container_mt',
        output='screen',
        composable_node_descriptions=[
            ComposableNode(
                package='isaac_ros_apriltag',
                plugin='nvidia::isaac_ros::apriltag::AprilTagNode',
                name='apriltag_wrist',
                parameters=[{
                    'use_sim_time': use_sim_time,
                    'family': tag_family,
                    'size': tag_size,
                    'max_tags': 16,
                    'tile_size': 4,
                }],
                remappings=[
                    ('image', '/camera/color/image_raw'),
                    ('camera_info', '/camera/color/camera_info'),
                    ('tag_detections', '/apriltag/wrist/detections'),
                ],
            ),
            ComposableNode(
                package='isaac_ros_apriltag',
                plugin='nvidia::isaac_ros::apriltag::AprilTagNode',
                name='apriltag_pi',
                parameters=[{
                    'use_sim_time': use_sim_time,
                    'family': tag_family,
                    'size': tag_size,
                    'max_tags': 16,
                    'tile_size': 4,
                }],
                remappings=[
                    ('image', '/pi_camera/image_raw'),
                    ('camera_info', '/pi_camera/camera_info'),
                    ('tag_detections', '/apriltag/pi/detections'),
                ],
            ),
        ],
    )

    return LaunchDescription([
        DeclareLaunchArgument('tag_size', default_value='0.06', description='Physical AprilTag edge length in meters'),
        DeclareLaunchArgument('tag_family', default_value='36h11', description='AprilTag family'),
        DeclareLaunchArgument('use_sim_time', default_value='false'),
        container,
    ])

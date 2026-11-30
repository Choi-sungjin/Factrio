"""Map-based sim test. Only the recycling server can forward Nav2's private velocity topic."""
from pathlib import Path
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterFile
from nav2_common.launch import RewrittenYaml


def generate_launch_description():
    root = Path(get_package_share_directory("turtlebot3_manipulation_bringup"))
    params = ParameterFile(RewrittenYaml(source_file=str(root/"config/nav2.yaml"), root_key="",
        param_rewrites={"use_sim_time": "true", "yaml_filename": LaunchConfiguration("map"),
                        "set_initial_pose": "true"}, value_rewrites={"KEEPOUT_ZONE_ENABLED": "false",
                        "SPEED_ZONE_ENABLED": "false"}, convert_types=True), allow_substs=True)
    servers = [("nav2_map_server", "map_server"), ("nav2_amcl", "amcl"),
               ("nav2_planner", "planner_server"), ("nav2_controller", "controller_server"),
               ("nav2_behaviors", "behavior_server"), ("nav2_bt_navigator", "bt_navigator")]
    nodes = []
    for package, name in servers:
        overrides = {"use_sim_time": True, "enable_stamped_cmd_vel": True}
        if name == "map_server":
            overrides["yaml_filename"] = LaunchConfiguration("map")
        if name == "amcl":
            overrides.update(set_initial_pose=True, initial_pose={"x": 0., "y": 0., "z": 0., "yaw": 0.})
        if name == "bt_navigator":
            overrides["wait_for_service_timeout"] = 10000
        if name == "controller_server":
            overrides.update({"FollowPath.batch_size": 250, "FollowPath.vx_max": .08, "FollowPath.wz_max": .35,
                              "general_goal_checker.xy_goal_tolerance": .06, "general_goal_checker.yaw_goal_tolerance": .12})
        nodes.append(Node(package=package, executable=name, name=name, parameters=[params, overrides],
                          remappings=[("cmd_vel", "/recycling_sim/nav_velocity"), ("scan", "/recycling_sim/scan")]))
    manager = Node(package="nav2_lifecycle_manager", executable="lifecycle_manager", name="recycling_nav_manager",
                   parameters=[{"autostart": True, "use_sim_time": True, "node_names": [n for _, n in servers]}])
    return LaunchDescription([DeclareLaunchArgument("map"), *nodes, manager])

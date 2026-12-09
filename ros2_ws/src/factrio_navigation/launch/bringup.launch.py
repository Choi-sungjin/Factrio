"""
pa18 주행 스택: 자기 몸 라이다 필터 + slam_toolbox + Nav2 + twist_mux + collision_monitor.

explore 모드에서는 explore_lite와 탐사 감독(explore_supervisor_node)도 띄운다.

  ros2 launch factrio_navigation bringup.launch.py mode:=explore
  ros2 launch factrio_navigation bringup.launch.py mode:=localize map:=~/factrio_maps/arena
  인자: use_sim_time(트윈 true), run_slam(false면 slam_toolbox를 다른 PC에서),
        map_dir·map_name(explore 저장 위치), explore_timeout_s

토픽 연결(모두 TwistStamped)
  /scan → scan_self_filter → /scan_filtered → slam_toolbox · 코스트맵 · collision_monitor
  controller·behavior → cmd_vel_nav → velocity_smoother → cmd_vel_nav_smoothed ─┐
  미션 보정 cmd_vel_mission(brain_mission_node cmd_vel_topic:=/cmd_vel_mission) ─┼→ twist_mux
  텔레옵 cmd_vel_teleop ───────────────────────────────────────────────────────┘
  twist_mux → cmd_vel_mux → collision_monitor → /cmd_vel → diff_drive_controller
"""
import os
from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterFile


# slam_toolbox 2.10은 lifecycle 노드다. bond로 묶으면(use_lifecycle_manager: true) activate 중
# bad_weak_ptr로 실패해서, bond 없이 SLAM 전용 lifecycle_manager(bond_timeout 0)로 configure·activate 한다.
# Nav2 글로벌 코스트맵은 SLAM이 map→odom TF를 낼 때까지 기다린다.
LIFECYCLE = {'use_lifecycle_manager': False}


def _slam_node(mode, cfg, clock, map_arg, start_pose):
    if mode == 'explore':
        return Node(package='slam_toolbox', executable='async_slam_toolbox_node',
                    name='slam_toolbox',
                    parameters=[str(cfg / 'slam_mapping.yaml'), clock, LIFECYCLE])
    map_file = os.path.expanduser(map_arg)
    if not map_file:
        raise RuntimeError('mode:=localize needs map:=<path without extension> '
                           '(slam_toolbox .posegraph/.data)')
    loc = {'map_file_name': map_file}
    if start_pose:
        # 로봇이 지도 원점(탐사 시작 자리)이 아닌 곳에 있으면 그 자세에서 위치추정을 시작한다
        x, y, yaw = (float(v) for v in start_pose.split(','))
        loc.update({'map_start_at_dock': False, 'map_start_pose': [x, y, yaw]})
    return Node(package='slam_toolbox', executable='localization_slam_toolbox_node',
                name='slam_toolbox',
                parameters=[str(cfg / 'slam_localization.yaml'), clock, LIFECYCLE, loc])


def start(context):
    def arg(name):
        return LaunchConfiguration(name).perform(context)

    cfg = Path(get_package_share_directory('factrio_navigation')) / 'config'
    mode = arg('mode')
    if mode not in ('explore', 'localize'):
        raise RuntimeError(f'mode must be explore or localize, got {mode!r}')
    clock = {'use_sim_time': arg('use_sim_time').lower() == 'true'}
    # $(find-pkg-share ...) 치환(bt_navigator 행동 트리 폴더)이 풀리게 allow_substs
    nav = ParameterFile(str(cfg / 'nav2_slam_params.yaml'), allow_substs=True)
    nodes = [
        Node(package='laser_filters', executable='scan_to_scan_filter_chain',
             name='scan_self_filter', parameters=[str(cfg / 'self_filter.yaml'), clock],
             remappings=[('scan', '/scan'), ('scan_filtered', '/scan_filtered')]),
    ]
    localizer = arg('localizer')
    use_amcl = mode == 'localize' and localizer == 'amcl'
    if localizer not in ('amcl', 'slam'):
        raise RuntimeError(f'localizer must be amcl or slam, got {localizer!r}')
    amcl_nodes = []
    if use_amcl:
        # 위치추정: map_server(<map>.yaml) + AMCL. 시작 자세는 start_pose(없으면 지도 원점 = 탐사를 시작한 자리)
        map_file = os.path.expanduser(arg('map'))
        if not map_file:
            raise RuntimeError('mode:=localize needs map:=<path without extension> (.yaml for AMCL)')
        x, y, yaw = (float(v) for v in arg('start_pose').split(',')) if arg('start_pose') else (0.0, 0.0, 0.0)
        amcl_nodes = [
            Node(package='nav2_map_server', executable='map_server', name='map_server',
                 parameters=[clock, {'yaml_filename': map_file + '.yaml'}]),
            Node(package='nav2_amcl', executable='amcl', name='amcl',
                 parameters=[str(cfg / 'amcl.yaml'), clock,
                             {'set_initial_pose': True,
                              'initial_pose': {'x': x, 'y': y, 'z': 0.0, 'yaw': yaw}}]),
        ]
        nodes += amcl_nodes
    elif arg('run_slam').lower() == 'true':
        nodes.append(_slam_node(mode, cfg, clock, arg('map'), arg('start_pose')))
        nodes.append(Node(package='nav2_lifecycle_manager', executable='lifecycle_manager',
                          name='lifecycle_manager_slam',
                          parameters=[clock, {'autostart': True, 'node_names': ['slam_toolbox'],
                                              'bond_timeout': 0.0}]))
    # explore 모드: 프런티어 목표가 모르는 칸 가장자리라 플래너가 모르는 칸을 지나가게 둔다
    planner_over = {'GridBased.allow_unknown': mode == 'explore'}
    lifecycle = (['map_server', 'amcl'] if use_amcl else []) + [
        'controller_server', 'planner_server', 'behavior_server', 'bt_navigator', 'velocity_smoother', 'collision_monitor']
    nodes += [
        Node(package='nav2_controller', executable='controller_server',
             parameters=[nav, clock], remappings=[('cmd_vel', 'cmd_vel_nav')]),
        Node(package='nav2_planner', executable='planner_server',
             parameters=[nav, clock, planner_over]),
        Node(package='nav2_behaviors', executable='behavior_server',
             parameters=[nav, clock], remappings=[('cmd_vel', 'cmd_vel_nav')]),
        Node(package='nav2_bt_navigator', executable='bt_navigator', parameters=[nav, clock]),
        Node(package='nav2_velocity_smoother', executable='velocity_smoother',
             parameters=[nav, clock],
             remappings=[('cmd_vel', 'cmd_vel_nav'),
                         ('cmd_vel_smoothed', 'cmd_vel_nav_smoothed')]),
        Node(package='twist_mux', executable='twist_mux', name='twist_mux',
             parameters=[str(cfg / 'twist_mux.yaml'), clock],
             remappings=[('cmd_vel_out', 'cmd_vel_mux')]),
        Node(package='nav2_collision_monitor', executable='collision_monitor',
             parameters=[str(cfg / 'collision_monitor.yaml'), clock]),
    ]
    if mode == 'explore':
        lifecycle.append('map_saver')
        supervisor = {'map_dir': os.path.expanduser(arg('map_dir')), 'map_name': arg('map_name'),
                      'explore_timeout_s': float(arg('explore_timeout_s'))}
        nodes += [
            Node(package='nav2_map_server', executable='map_saver_server', name='map_saver',
                 parameters=[nav, clock]),
            Node(package='explore_lite', executable='explore', name='explore_node',
                 parameters=[str(cfg / 'explore.yaml'), clock]),
            Node(package='factrio_navigation', executable='explore_supervisor_node',
                 name='explore_supervisor', parameters=[clock, supervisor]),
        ]
    nodes.append(Node(package='nav2_lifecycle_manager', executable='lifecycle_manager',
                      name='lifecycle_manager_navigation',
                      parameters=[clock, {'autostart': True, 'node_names': lifecycle,
                                          'bond_timeout': 10.0}]))
    return nodes


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument('mode', default_value='localize'),
        DeclareLaunchArgument('map', default_value=''),
        # localize 시작 자세 "x,y,yaw"(지도, rad). 비우면 지도 원점. 나중에 옮기려면 /initialpose
        DeclareLaunchArgument('start_pose', default_value=''),
        DeclareLaunchArgument('use_sim_time', default_value='false'),
        # localize 모드 위치추정기: amcl(map_server + AMCL, 기본) | slam(slam_toolbox localization)
        DeclareLaunchArgument('localizer', default_value='amcl'),
        DeclareLaunchArgument('run_slam', default_value='true'),
        DeclareLaunchArgument('map_dir', default_value='~/factrio_maps'),
        DeclareLaunchArgument('map_name', default_value='arena'),
        DeclareLaunchArgument('explore_timeout_s', default_value='900'),
        OpaqueFunction(function=start),
    ])

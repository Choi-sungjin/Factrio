import math
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

import yaml
from ament_index_python.packages import get_package_share_directory as share
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, EmitEvent, IncludeLaunchDescription, OpaqueFunction
from launch.actions import RegisterEventHandler
from launch.events import matches_action
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import LifecycleNode, Node
from launch_ros.event_handlers import OnStateTransition
from launch_ros.events.lifecycle import ChangeState
from launch_ros.parameter_descriptions import ParameterValue
from lifecycle_msgs.msg import Transition

NAV_SERVERS = [('nav2_controller', 'controller_server'), ('nav2_planner', 'planner_server'),
               ('nav2_behaviors', 'behavior_server'), ('nav2_bt_navigator', 'bt_navigator'),
               ('nav2_velocity_smoother', 'velocity_smoother'), ('nav2_collision_monitor', 'collision_monitor')]
ARM = ['joint1', 'joint2', 'joint3', 'joint4']
GRIPPER_OPEN = 0.0229
PI_CAMERA = ['0.0764', '0.0', '0.0706', '-0.5', '0.5', '-0.5', '0.5']
GENERATED = Path(tempfile.gettempdir()) / 'astrav2'
CAMERA_PORT = 8554
CAMERA_STREAMS = [f'{camera}_{image}' for camera in ('d435', 'pi') for image in ('rgb', 'depth')]


def include(package, name, **arguments):
    return IncludeLaunchDescription(PythonLaunchDescriptionSource(str(Path(share(package)) / 'launch' / name)),
                                    launch_arguments={k: str(v) for k, v in arguments.items()}.items())


def lifecycle(name, nodes):
    return Node(package='nav2_lifecycle_manager', executable='lifecycle_manager', name=name,
                parameters=[{'use_sim_time': True, 'autostart': True, 'bond_timeout': 10.0, 'node_names': nodes}])


def nav_params(mode, use_known_items=False):
    path = Path(share('astra_bringup')) / 'config' / 'nav2.yaml'
    if mode == 'map' and use_known_items:
        return str(path)
    params = yaml.safe_load(path.read_text())
    for costmap in ('local_costmap', 'global_costmap'):
        if 'items_layer' in params[costmap][costmap]['ros__parameters']['plugins']:
            params[costmap][costmap]['ros__parameters']['plugins'].remove('items_layer')
    GENERATED.mkdir(parents=True, exist_ok=True)
    out = GENERATED / ('nav2_no_items.yaml' if mode == 'map' else 'nav2_slam.yaml')
    out.write_text(yaml.safe_dump(params))
    return str(out)


def localization(mode, nav, pose, use_known_items=False):
    x, y, yaw = pose
    maps = Path(share('astra_bringup')) / 'maps'
    if mode == 'map':
        world_to_map = ['0', '0', '0']
        nodes = [
            Node(package='nav2_map_server', executable='map_server', name='map_server',
                 parameters=[nav, {'yaml_filename': str(maps / 'arena.yaml')}]),
        ]
        managed = ['map_server']
        if use_known_items:
            nodes.append(
                Node(package='nav2_map_server', executable='map_server', name='items_map_server',
                     parameters=[{'use_sim_time': True, 'yaml_filename': str(maps / 'items.yaml'),
                                  'topic_name': 'known_items', 'frame_id': 'map'}]))
            managed.append('items_map_server')
        nodes.append(
            Node(package='nav2_amcl', executable='amcl', name='amcl',
                 parameters=[nav, {'initial_pose': {'x': x, 'y': y, 'z': 0.0, 'yaw': yaw}}]))
        managed.append('amcl')
        nodes.append(lifecycle('localization_manager', managed))
    else:
        world_to_map = [str(x), str(y), str(yaw)]
        slam = LifecycleNode(
            package='slam_toolbox', executable='async_slam_toolbox_node', name='slam_toolbox', namespace='',
            parameters=[str(Path(share('slam_toolbox')) / 'config' / 'mapper_params_online_async.yaml'), {
                'use_sim_time': True, 'use_lifecycle_manager': False, 'odom_frame': 'odom', 'map_frame': 'map',
                'base_frame': 'base_footprint', 'scan_topic': '/scan', 'mode': 'mapping', 'resolution': 0.025,
                'max_laser_range': 8.0, 'map_update_interval': 1.0, 'minimum_time_interval': 0.25,
                'minimum_travel_distance': 0.05, 'minimum_travel_heading': 0.05, 'transform_timeout': 0.5,
                'tf_buffer_duration': 30.0}])
        configure = EmitEvent(event=ChangeState(lifecycle_node_matcher=matches_action(slam),
                                                transition_id=Transition.TRANSITION_CONFIGURE))
        activate = RegisterEventHandler(OnStateTransition(
            target_lifecycle_node=slam, start_state='configuring', goal_state='inactive',
            entities=[EmitEvent(event=ChangeState(lifecycle_node_matcher=matches_action(slam),
                                                  transition_id=Transition.TRANSITION_ACTIVATE))]))
        nodes = [slam, configure, activate]
    tf = Node(package='tf2_ros', executable='static_transform_publisher', name='world_to_map',
              arguments=['--x', world_to_map[0], '--y', world_to_map[1], '--yaw', world_to_map[2],
                         '--frame-id', 'world', '--child-frame-id', 'map'],
              parameters=[{'use_sim_time': True}])
    return [tf, *nodes]


def navigation(nav):
    remaps = {'controller_server': [('cmd_vel', 'cmd_vel_nav')], 'behavior_server': [('cmd_vel', 'cmd_vel_nav')],
              'velocity_smoother': [('cmd_vel', 'cmd_vel_nav')]}
    nodes = [Node(package=package, executable=name, name=name, parameters=[nav], remappings=remaps.get(name, []))
             for package, name in NAV_SERVERS]
    return [*nodes, lifecycle('navigation_manager', [name for _, name in NAV_SERVERS])]


def cumotion_urdf():
    description = Path(share('waffle_description'))
    tree = ET.parse(description / 'urdf' / 'waffle.urdf')
    for joint in tree.getroot().iter('joint'):
        if joint.get('type') == 'fixed' or joint.get('name') in ARM:
            continue
        if joint.get('type') == 'prismatic':
            origin = joint.find('origin')
            xyz = [float(v) for v in origin.get('xyz').split()]
            axis = [float(v) for v in joint.find('axis').get('xyz').split()]
            origin.set('xyz', ' '.join(str(p + GRIPPER_OPEN * a) for p, a in zip(xyz, axis)))
        joint.set('type', 'fixed')
        for tag in ('axis', 'limit', 'mimic', 'dynamics'):
            for child in joint.findall(tag):
                joint.remove(child)
    for mesh in tree.getroot().iter('mesh'):
        mesh.set('filename', mesh.get('filename').replace('package://waffle_description/', f'{description}/'))
    GENERATED.mkdir(parents=True, exist_ok=True)
    out = GENERATED / 'waffle_cumotion.urdf'
    tree.write(out, encoding='utf-8', xml_declaration=True)
    return str(out)


def manipulation(planner):
    config = Path(share('astra_bringup')) / 'config'
    if planner == 'cumotion':
        action = '/cumotion/move_group'
        nodes = [include('isaac_ros_cumotion', 'isaac_ros_cumotion.launch.py', **{
            'cumotion_action_server.urdf_file_path': cumotion_urdf(),
            'cumotion_action_server.xrdf_file_path': str(config / 'waffle.xrdf'),
            'cumotion_action_server.read_esdf_world': 'false'})]
    else:
        action = '/move_action'
        nodes = [include('waffle_bringup', 'move_group.launch.py', rviz='false', use_sim_time='true')]
    grasp = Node(package='astra_manipulation', executable='grasp_server', name='grasp_server', output='screen',
                 parameters=[str(config / 'grasp.yaml'), str(config / 'world.yaml'), {'planner_action': action}])
    vision = Node(package='astra_manipulation', executable='grasp_vision', name='grasp_vision', output='screen',
                  parameters=[{'use_sim_time': True}])
    return [*nodes, grasp, vision]


def mission(legacy, mode, arena_set):
    if legacy == 'true':
        controller, params = 'sort_mission', {'use_sim_time': True}
    else:
        controller = 'visual_step'
        params = {'use_sim_time': True,
                  'set_name': ParameterValue(arena_set if mode == 'map' else '', value_type=str)}
    return [
        Node(package='astra_manipulation', executable='sort_vision', name='sort_vision', output='screen',
             parameters=[{'use_sim_time': True}]),
        Node(package='astra_mission', executable=controller, name=controller, output='screen',
             parameters=[params]),
    ]


def camera_port(value):
    port = int(value)
    if not 1 <= port <= 65535:
        raise ValueError(f'camera_port must be 1..65535, got {value}')
    return port


def cameras(server, port, reliable, transport, urls):
    nodes = []
    if server == 'true':
        nodes.append(Node(package='astra_camera', executable='rtsp_server', name='rtsp_server', output='screen',
                          parameters=[{'use_sim_time': True, 'port': port, 'source_reliable': reliable == 'true'}]))
    nodes.append(Node(package='astra_camera', executable='rtsp_client', name='rtsp_client', output='screen',
                      parameters=[{'use_sim_time': True, 'transport': ParameterValue(transport, value_type=str),
                                   **{f'{stream}_url': ParameterValue(url, value_type=str)
                                      for stream, url in urls.items()}}]))
    return nodes


def start(context):
    def arg(name):
        return LaunchConfiguration(name).perform(context)

    use_known_items = arg('known_items') == 'true'
    nav = nav_params(arg('localization'), use_known_items)
    pose = (float(arg('x')), float(arg('y')), math.radians(float(arg('yaw_deg'))))
    actions = []
    if arg('robot') == 'true':
        actions.append(include('waffle_bringup', 'robot.launch.py', mode='virtual', opencr_port=arg('opencr_port'),
                               stow=arg('stow'), use_sim_time='true'))
    actions.append(Node(package='tf2_ros', executable='static_transform_publisher', name='pi_camera_factrio_tf',
                        arguments=['--x', PI_CAMERA[0], '--y', PI_CAMERA[1], '--z', PI_CAMERA[2],
                                   '--qx', PI_CAMERA[3], '--qy', PI_CAMERA[4], '--qz', PI_CAMERA[5],
                                   '--qw', PI_CAMERA[6], '--frame-id', 'base_link',
                                   '--child-frame-id', 'pi_camera_factrio_optical_frame'],
                        parameters=[{'use_sim_time': True}]))
    actions += cameras(arg('start_camera_server'), camera_port(arg('camera_port')),
                       arg('camera_source_reliable'), arg('camera_transport'), {s: arg(f'{s}_url') for s in CAMERA_STREAMS})
    actions += localization(arg('localization'), nav, pose, use_known_items)
    if arg('arm') == 'true' and arg('localization') == 'map' and use_known_items:
        actions.append(Node(package='astra_bringup', executable='item_map.py', parameters=[{'use_sim_time': True}]))
    if arg('navigation') == 'true':
        actions += navigation(nav)
    if arg('arm') == 'true':
        actions += manipulation(arg('planner'))
    if arg('mission') == 'true':
        actions += mission(arg('legacy_sort'), arg('localization'), arg('arena_set'))
    if arg('foxglove') == 'true':
        actions.append(Node(
            package='foxglove_bridge', executable='foxglove_bridge', name='foxglove_bridge', output='screen',
            parameters=[{
                'use_sim_time': True,
                'port': int(arg('foxglove_port')),
                'address': '0.0.0.0',
                'send_buffer_limit': 50000000,
                'use_compression': True,
                'max_qos_depth': 50,
                'asset_uri_allowlist': ['^package://.*'],
            }],
        ))
    return actions


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument('robot', default_value='true', choices=['true', 'false'],
                              description='waffle_bringup mode:=virtual (ros2_control on the Isaac virtual OpenCR)'),
        DeclareLaunchArgument('opencr_port', default_value='/tmp/astrav2-opencr',
                              description='virtual OpenCR PTY as seen here, e.g. /host-pts/N in the runtime container'),
        DeclareLaunchArgument('stow', default_value='false', choices=['true', 'false'],
                              description='move the arm to stow after bringup (the sim already starts in stow)'),
        DeclareLaunchArgument('localization', default_value='map', choices=['map', 'slam'],
                              description='map: arena map + AMCL, slam: slam_toolbox mapping'),
        DeclareLaunchArgument('known_items', default_value='false', choices=['true', 'false'],
                              description='load static /known_items floor item map into Nav2 costmaps'),
        DeclareLaunchArgument('navigation', default_value='false', choices=['true', 'false'],
                              description='launch Nav2 navigation stack (false for direct /cmd_vel + LiDAR stop)'),
        DeclareLaunchArgument('foxglove', default_value='true', choices=['true', 'false'],
                              description='launch foxglove_bridge WebSocket server'),
        DeclareLaunchArgument('foxglove_port', default_value='8765',
                              description='foxglove_bridge WebSocket port'),
        DeclareLaunchArgument('arm', default_value='true', choices=['true', 'false']),
        DeclareLaunchArgument('mission', default_value=LaunchConfiguration('arm'), choices=['true', 'false']),
        DeclareLaunchArgument('legacy_sort', default_value='false', choices=['true', 'false'],
                              description='mission controller: false visual_step (sim), true legacy sort_mission'),
        DeclareLaunchArgument('arena_set', default_value='set_1',
                              description='visual_step set_name for fixed bin matching with localization:=map; '
                                          'slam passes empty'),
        DeclareLaunchArgument('planner', default_value='cumotion', choices=['cumotion', 'moveit']),
        DeclareLaunchArgument('x', default_value='-1.442', description='robot start x in world (sim) frame'),
        DeclareLaunchArgument('y', default_value='-1.822', description='robot start y in world (sim) frame'),
        DeclareLaunchArgument('yaw_deg', default_value='0.0', description='robot start yaw in world (sim) frame'),
        DeclareLaunchArgument('start_camera_server', default_value='true', choices=['true', 'false'],
                              description='serve /astra/source/* over RTSP here; false when another host serves them'),
        DeclareLaunchArgument('camera_port', default_value=str(CAMERA_PORT),
                              description='RTSP listener port of rtsp_server and of the default localhost URLs'),
        DeclareLaunchArgument('camera_source_reliable', default_value='true', choices=['true', 'false'],
                              description='rtsp_server source QoS: true reliable (sim), false best effort (sensors)'),
        DeclareLaunchArgument('camera_transport', default_value='tcp', choices=['tcp', 'udp'],
                              description='rtsp_client RTP transport: tcp interleaved, udp may drop frames on loss'),
        *[DeclareLaunchArgument(f'{stream}_url',
                                default_value=['rtsp://127.0.0.1:', LaunchConfiguration('camera_port'),
                                               f'/{stream.replace("_", "/")}'],
                                description=f'RTSP URL the client decodes {stream} from; empty disables it')
          for stream in CAMERA_STREAMS],
        OpaqueFunction(function=start),
    ])

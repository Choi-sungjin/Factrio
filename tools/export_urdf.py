#!/usr/bin/env python3
"""Expand factrio_description URDF and resolve package:// mesh paths for MuJoCo / Isaac Sim."""
import argparse
import xml.etree.ElementTree as ET
from pathlib import Path

import xacro
from ament_index_python.packages import get_package_share_directory as share


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path, help='Destination .urdf file path')
    parser.add_argument('--project3-cameras', default='true', choices=['true', 'false'])
    parser.add_argument('--wrist-bracket-mass', default='0.010')
    parser.add_argument('--pi-camera-driver-flip-180', default='true', choices=['true', 'false'])
    parser.add_argument('--keep-ros2-control', action='store_true')
    args = parser.parse_args()

    xacro_path = Path(share('factrio_description')) / 'urdf/turtlebot3_manipulation.urdf.xacro'
    doc = xacro.process_file(
        str(xacro_path),
        mappings={
            'use_sim': 'true',
            'project3_cameras': args.project3_cameras,
            'wrist_bracket_mass': str(args.wrist_bracket_mass),
            'pi_camera_driver_flip_180': args.pi_camera_driver_flip_180,
        },
    )
    root = ET.fromstring(doc.toxml())
    if not args.keep_ros2_control:
        for ctrl in list(root.findall('ros2_control')):
            root.remove(ctrl)
    for mesh in root.findall('.//mesh'):
        fn = mesh.get('filename', '')
        if fn.startswith('package://'):
            pkg, rel = fn.removeprefix('package://').split('/', 1)
            resolved = (Path(share(pkg)) / rel).resolve(strict=True)
            mesh.set('filename', str(resolved))

    args.output.parent.mkdir(parents=True, exist_ok=True)
    ET.ElementTree(root).write(args.output, encoding='utf-8', xml_declaration=True)
    print(f'Exported standalone URDF -> {args.output}')


if __name__ == '__main__':
    main()

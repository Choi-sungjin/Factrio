from glob import glob
import os
from setuptools import find_packages, setup

package_name = 'factrio_mcp'

setup(
    name=package_name,
    version='1.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages', [f'resource/{package_name}']),
        (f'share/{package_name}', ['package.xml']),
        (f'share/{package_name}/launch', glob('launch/*.py')),
        (f'share/{package_name}/config', glob('config/*')),
        (f'share/{package_name}/rag/docs', glob('rag/docs/*.md')),
        (f'share/{package_name}/rag/store', glob('rag/store/*')),
        (f'share/{package_name}/scripts', glob('scripts/*.sh')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='Seok Min Hong',
    maintainer_email='hsmint@frontier.local',
    description='Factrio MCP server, ROS 2 session node, Unified Hybrid RAG, and PC launch stack.',
    license='Apache-2.0',
    entry_points={
        'console_scripts': [
            'mcp_server = factrio_mcp.mcp_server:main',
            'session_node = factrio_mcp.session_node:main',
            'rag_query = factrio_mcp.rag_engine:main',
            'ros2_cam_decompress = factrio_mcp.ros2_cam_decompress:main',
        ],
    },
)

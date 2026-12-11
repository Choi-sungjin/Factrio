import os
from glob import glob
from setuptools import find_packages, setup

package_name = 'factrio_bringup'

setup(
    name=package_name,
    version='0.1.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        (os.path.join('share', package_name, 'launch'), glob('launch/*.py')),
        (os.path.join('share', package_name, 'scripts'), glob('scripts/*.sh')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='Seok Min Hong',
    maintainer_email='hsmint@frontier.local',
    description='Unified ROS 2 bringup package for Factrio (Pi, PC, and Console).',
    license='Apache-2.0',
    entry_points={
        'console_scripts': [
            'write_fastdds_peers = factrio_bringup.write_fastdds_peers:main',
            'pi_lidar_estop = factrio_bringup.pi_lidar_estop:main',
            'pi_cam_bridge = factrio_bringup.pi_cam_bridge:main',
            'ros2_cam_compress = factrio_bringup.ros2_cam_compress:main',
            'pi_arm_park = factrio_bringup.pi_arm_park:main',
            'pi_arm_unpark = factrio_bringup.pi_arm_unpark:main',
        ],
    },
)

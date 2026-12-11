import os
from glob import glob
from setuptools import find_packages, setup

package_name = 'factrio_pi_bringup'

setup(
    name=package_name,
    version='0.1.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        (os.path.join('share', package_name, 'launch'), glob('launch/*.py')),
        (os.path.join('share', package_name, 'config'), glob('config/*')),
        (os.path.join('share', package_name, 'scripts'), glob('scripts/*')),
        (os.path.join('share', package_name, 'firmware'), glob('firmware/*')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='Astra Team',
    maintainer_email='hsmint@frontier.local',
    description='Raspberry Pi hardware bringup and local safety guard for Factrio / Astra.',
    license='MIT',
    entry_points={
        'console_scripts': [
            'pi_lidar_estop = factrio_pi_bringup.pi_lidar_estop:main',
            'pi_cam_bridge = factrio_pi_bringup.pi_cam_bridge:main',
            'ros2_cam_compress = factrio_pi_bringup.ros2_cam_compress:main',
            'pi_arm_park = factrio_pi_bringup.pi_arm_park:main',
            'pi_arm_unpark = factrio_pi_bringup.pi_arm_unpark:main',
            'write_fastdds_peers = factrio_pi_bringup.write_fastdds_peers:main',
        ],
    },
)

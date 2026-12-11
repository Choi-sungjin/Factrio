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
        ],
    },
)

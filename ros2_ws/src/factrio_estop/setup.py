from setuptools import find_packages, setup

package_name = 'factrio_estop'

setup(
    name=package_name,
    version='0.1.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='Seok Min Hong',
    maintainer_email='hsmint@frontier.local',
    description='Pi-local 50Hz LiDAR emergency stop guard for Factrio.',
    license='Apache-2.0',
    entry_points={
        'console_scripts': [
            'lidar_estop = factrio_estop.lidar_estop:main',
        ],
    },
)

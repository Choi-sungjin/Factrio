from setuptools import find_packages, setup

package_name = 'factrio_console'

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
    maintainer='Astra Team',
    maintainer_email='hsmint@frontier.local',
    description='FastDDS unicast peer generator and console utilities for Factrio / Astra.',
    license='MIT',
    entry_points={
        'console_scripts': [
            'write_fastdds_peers = factrio_console.write_fastdds_peers:main',
        ],
    },
)

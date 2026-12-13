FROM ros:lyrical-ros-base

ENV DEBIAN_FRONTEND=noninteractive \
    ROS_DISTRO=lyrical \
    RMW_IMPLEMENTATION=rmw_fastrtps_cpp \
    LANG=C.UTF-8 \
    LC_ALL=C.UTF-8

RUN apt-get update && apt-get upgrade -y && apt-get install -y --no-install-recommends \
      build-essential \
      cmake \
      git \
      pkg-config \
      curl \
      ca-certificates \
      ffmpeg \
      iputils-ping \
      net-tools \
      libjpeg-dev \
      zlib1g-dev \
      libopencv-dev \
      python3-colcon-common-extensions \
      python3-rosdep \
      python3-pip \
      python3-numpy \
      python3-opencv \
      python3-pil \
      python3-requests \
      python3-yaml \
      ros-lyrical-navigation2 \
      ros-lyrical-nav2-bringup \
      ros-lyrical-foxglove-bridge \
      ros-lyrical-apriltag-ros \
      ros-lyrical-ros2-control \
      ros-lyrical-ros2-controllers \
      ros-lyrical-hardware-interface \
      ros-lyrical-controller-interface \
      ros-lyrical-realtime-tools \
      ros-lyrical-control-toolbox \
      ros-lyrical-angles \
      ros-lyrical-robot-state-publisher \
      ros-lyrical-joint-state-publisher \
      ros-lyrical-xacro \
      ros-lyrical-cv-bridge \
      ros-lyrical-image-transport \
      ros-lyrical-compressed-image-transport \
      ros-lyrical-rosbag2-storage-mcap \
      ros-lyrical-tf2-ros \
      ros-lyrical-tf2-tools \
      ros-lyrical-rmw-fastrtps-cpp \
      ros-lyrical-rviz2 \
    && rm -rf /var/lib/apt/lists/* \
    && pip3 install --no-cache-dir --break-system-packages pupil-apriltags

RUN echo "source /opt/ros/lyrical/setup.bash" >> /etc/bash.bashrc \
 && echo "[ -f /astra/install-exp/setup.bash ] && source /astra/install-exp/setup.bash" >> /etc/bash.bashrc

WORKDIR /astra

CMD ["sleep", "infinity"]

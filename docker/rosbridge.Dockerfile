# syntax=docker/dockerfile:1
# rosbridge server for robots without a native rosbridge installation.
#
#   docker build -f docker/rosbridge.Dockerfile -t rosbridge:noetic .
#   docker build -f docker/rosbridge.Dockerfile -t rosbridge:jazzy --build-arg ROS_DISTRO=jazzy .
#   docker run --rm --network host --ipc host rosbridge:noetic
#
# Host networking from the server to the robot's ROS master (ROS 1, set
# ROS_MASTER_URI if it is not local) or DDS participants (ROS 2, set ROS_DOMAIN_ID if
# it is not 0). It listens on port 9090.

ARG ROS_DISTRO=noetic
FROM ros:${ROS_DISTRO}-ros-base

RUN apt-get update \
    && apt-get install -y --no-install-recommends "ros-${ROS_DISTRO}-rosbridge-server" \
    && rm -rf /var/lib/apt/lists/*

EXPOSE 9090
CMD ["bash", "-c", "if [ \"$ROS_VERSION\" = 1 ]; then exec roslaunch rosbridge_server rosbridge_websocket.launch; else exec ros2 launch rosbridge_server rosbridge_websocket_launch.xml; fi"]

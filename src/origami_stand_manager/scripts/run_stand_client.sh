#!/bin/bash
set -e

source /opt/ros/noetic/setup.bash
source "$HOME/catkin_ws/devel/setup.bash"

exec /usr/bin/python3   "$HOME/catkin_ws/src/origami_stand_manager/scripts/origami_stand_client.py"   "$@"

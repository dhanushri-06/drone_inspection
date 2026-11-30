"""ros2 launch drone_inspection inspection.launch.py [replay:=/path/to/images_or_video]"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration, PythonExpression
from launch_ros.actions import Node


def generate_launch_description():
    params = os.path.join(get_package_share_directory("drone_inspection"), "config", "params.yaml")
    replay = LaunchConfiguration("replay")
    return LaunchDescription([
        DeclareLaunchArgument("replay", default_value="", description="video/image folder to replay instead of a camera"),
        Node(package="drone_inspection", executable="detector_node", name="defect_detector",
             parameters=[params], output="screen"),
        Node(package="drone_inspection", executable="video_publisher", name="video_publisher",
             parameters=[{"source": replay, "fps": 10.0}], output="screen",
             condition=IfCondition(PythonExpression(["'", replay, "' != ''"]))),
    ])

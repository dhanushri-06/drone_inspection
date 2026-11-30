from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument("weights", default_value="models/best.pt"),
        DeclareLaunchArgument("anomaly_model", default_value="models/anomaly_patchcore.pt"),
        DeclareLaunchArgument("image_topic", default_value="/camera/image_raw"),
        DeclareLaunchArgument("use_airsim_bridge", default_value="false"),
        Node(package="drone_inspection", executable="inspection_node", output="screen",
             parameters=[{"weights": LaunchConfiguration("weights"),
                          "anomaly_model": LaunchConfiguration("anomaly_model"),
                          "image_topic": LaunchConfiguration("image_topic")}]),
        # Start this one manually when using AirSim:  ros2 run drone_inspection airsim_camera_bridge
    ])

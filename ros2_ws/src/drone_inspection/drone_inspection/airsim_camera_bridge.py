"""Publishes the AirSim front camera as a ROS 2 image topic (simple alternative to airsim_ros_pkg).

Needs `pip install airsim` (or the community 'colosseum' fork) and a running AirSim environment.
"""
import airsim
import numpy as np
import rclpy
from cv_bridge import CvBridge
from rclpy.node import Node
from sensor_msgs.msg import Image


class AirSimCameraBridge(Node):
    def __init__(self):
        super().__init__("airsim_camera_bridge")
        self.declare_parameter("camera", "front_center")
        self.declare_parameter("rate_hz", 15.0)
        self.declare_parameter("topic", "/camera/image_raw")
        self.cam = self.get_parameter("camera").value
        self.client = airsim.MultirotorClient()
        self.client.confirmConnection()
        self.bridge = CvBridge()
        self.pub = self.create_publisher(Image, self.get_parameter("topic").value, 1)
        self.create_timer(1.0 / float(self.get_parameter("rate_hz").value), self.tick)

    def tick(self):
        r = self.client.simGetImages([airsim.ImageRequest(self.cam, airsim.ImageType.Scene, False, False)])[0]
        if r.width == 0:
            return
        img = np.frombuffer(r.image_data_uint8, dtype=np.uint8).reshape(r.height, r.width, 3)   # BGR
        msg = self.bridge.cv2_to_imgmsg(img, "bgr8")
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = "camera"
        self.pub.publish(msg)


def main():
    rclpy.init()
    rclpy.spin(AirSimCameraBridge())
    rclpy.shutdown()


if __name__ == "__main__":
    main()

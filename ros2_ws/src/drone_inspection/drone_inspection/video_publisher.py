"""Publishes a video file or a folder of images as a camera topic.

Lets you test the detector node WITHOUT a simulator (and replay real drone footage):
    ros2 run drone_inspection video_publisher --ros-args -p source:=/path/to/test_images -p fps:=10.0
"""
from pathlib import Path

import cv2
import rclpy
from cv_bridge import CvBridge
from rclpy.node import Node
from sensor_msgs.msg import Image

EXTS = {".jpg", ".jpeg", ".png", ".bmp"}


class VideoPublisher(Node):
    def __init__(self):
        super().__init__("video_publisher")
        self.declare_parameter("source", "")
        self.declare_parameter("topic", "/camera/image_raw")
        self.declare_parameter("fps", 10.0)
        self.declare_parameter("loop", True)
        src = Path(self.get_parameter("source").value)
        self.loop = self.get_parameter("loop").value
        self.files = sorted(p for p in src.rglob("*") if p.suffix.lower() in EXTS) if src.is_dir() else None
        self.cap = None if self.files else cv2.VideoCapture(str(src))
        self.i, self.bridge = 0, CvBridge()
        self.pub = self.create_publisher(Image, self.get_parameter("topic").value, 1)
        self.create_timer(1.0 / self.get_parameter("fps").value, self.tick)

    def tick(self):
        if self.files:
            if self.i >= len(self.files):
                if not self.loop: return
                self.i = 0
            frame = cv2.imread(str(self.files[self.i])); self.i += 1
        else:
            ok, frame = self.cap.read()
            if not ok:
                if not self.loop: return
                self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0); ok, frame = self.cap.read()
        msg = self.bridge.cv2_to_imgmsg(frame, "bgr8")
        msg.header.stamp = self.get_clock().now().to_msg(); msg.header.frame_id = "camera"
        self.pub.publish(msg)


def main():
    rclpy.init(); n = VideoPublisher()
    try:
        rclpy.spin(n)
    except KeyboardInterrupt:
        pass
    n.destroy_node(); rclpy.try_shutdown()

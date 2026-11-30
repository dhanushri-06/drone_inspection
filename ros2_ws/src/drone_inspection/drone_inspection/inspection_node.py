"""ROS 2 node: camera image in -> detections / anomaly score / annotated image out.

Subscribes : <image_topic>                       sensor_msgs/Image
Publishes  : /inspection/detections_json         std_msgs/String   (one JSON object per frame)
             /inspection/annotated               sensor_msgs/Image (boxes + heat-map overlay)
             /inspection/anomaly_score           std_msgs/Float32  (max normalised anomaly, 0..1)
             /inspection/latency_ms              std_msgs/Float32

Requires `pip install -e .` of the main project in the SAME python environment that runs ROS.
"""
import json

import rclpy
from cv_bridge import CvBridge
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
from sensor_msgs.msg import Image
from std_msgs.msg import Float32, String

from droneinspect.fusion import FusionConfig
from droneinspect.hybrid import HybridDetector
from droneinspect.utils import load_config


class InspectionNode(Node):
    def __init__(self):
        super().__init__("inspection_node")
        cfg = load_config()
        P = self.declare_parameter
        P("image_topic", "/camera/image_raw")
        P("weights", "models/best.pt")
        P("anomaly_model", "")                    # empty = baseline YOLO only
        P("device", "cuda:0")
        P("imgsz", 640)
        P("process_every_n", 1)                   # >1 = skip frames to protect the latency budget
        P("base_conf", cfg["fusion"]["base_conf"])
        P("rare_conf", cfg["fusion"]["rare_conf"])
        P("anomaly_confirm", cfg["fusion"]["anomaly_confirm"])

        fcfg = FusionConfig.from_dict({**cfg["fusion"],
                                       "base_conf": self.get_parameter("base_conf").value,
                                       "rare_conf": self.get_parameter("rare_conf").value,
                                       "anomaly_confirm": self.get_parameter("anomaly_confirm").value})
        self.det = HybridDetector(
            self.get_parameter("weights").value, cfg["classes"], cfg["rare_classes"],
            self.get_parameter("anomaly_model").value or None, fcfg,
            self.get_parameter("imgsz").value, self.get_parameter("device").value,
            cfg["anomaly"]["infer_size"])
        self.every = int(self.get_parameter("process_every_n").value)
        self.bridge, self.count, self.lat = CvBridge(), 0, []

        # depth=1 + best-effort: always process the NEWEST frame, drop stale ones
        qos = QoSProfile(history=HistoryPolicy.KEEP_LAST, depth=1, reliability=ReliabilityPolicy.BEST_EFFORT)
        self.create_subscription(Image, self.get_parameter("image_topic").value, self.on_image, qos)
        self.pub_json = self.create_publisher(String, "/inspection/detections_json", 10)
        self.pub_img = self.create_publisher(Image, "/inspection/annotated", 1)
        self.pub_score = self.create_publisher(Float32, "/inspection/anomaly_score", 10)
        self.pub_lat = self.create_publisher(Float32, "/inspection/latency_ms", 10)
        self.get_logger().info("inspection_node ready")

    def on_image(self, msg: Image):
        self.count += 1
        if self.count % self.every:
            return
        frame = self.bridge.imgmsg_to_cv2(msg, "bgr8")
        dets, amap, t = self.det.predict(frame)

        payload = {"stamp": msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9,
                   "frame_id": msg.header.frame_id, "latency_ms": round(t["total_ms"], 1),
                   "detections": [d.to_dict() for d in dets]}
        self.pub_json.publish(String(data=json.dumps(payload)))
        self.pub_score.publish(Float32(data=float(amap.max()) if amap is not None else 0.0))
        self.pub_lat.publish(Float32(data=float(t["total_ms"])))

        out = self.bridge.cv2_to_imgmsg(self.det.draw(frame, dets, amap), "bgr8")
        out.header = msg.header
        self.pub_img.publish(out)

        self.lat.append(t["total_ms"])
        if len(self.lat) >= 50:
            a = sorted(self.lat)
            self.get_logger().info(f"latency over 50 frames: mean {sum(a)/len(a):.1f} ms, "
                                   f"p95 {a[int(0.95*len(a))]:.1f} ms")
            self.lat.clear()


def main():
    rclpy.init()
    node = InspectionNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()

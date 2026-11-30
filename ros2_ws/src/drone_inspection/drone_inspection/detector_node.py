"""ROS 2 node: camera image in  ->  defect detections out (Phase 6, Objective 5).

Subscribes
  <image_topic>        sensor_msgs/Image        (default /camera/image_raw)
  <gps_topic>          sensor_msgs/NavSatFix    (optional; geotags each defect)
Publishes
  /inspection/detections   vision_msgs/Detection2DArray
  /inspection/annotated    sensor_msgs/Image (boxes drawn — view in rqt_image_view / RViz)
  /inspection/latency_ms   std_msgs/Float32
Writes
  <log_dir>/detections_<timestamp>.csv  (frame, time, lat, lon, alt, class, conf, anomaly, box)
  <log_dir>/frames/*.jpg                 (annotated frames that contain a defect)

Design notes for the report:
  * Inference runs in the subscription callback with a queue depth of 1 and
    'drop if busy' logic, so a slow model never builds up a backlog of stale frames
    (the drone keeps moving; old frames are worthless).
  * The model code is the SAME hybrid_predict() used in offline evaluation -> what you
    measured offline is what flies.
"""
import csv
import sys
import time
from datetime import datetime
from pathlib import Path

import cv2
import rclpy
from cv_bridge import CvBridge
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
from sensor_msgs.msg import Image, NavSatFix
from std_msgs.msg import Float32
from vision_msgs.msg import Detection2D, Detection2DArray, ObjectHypothesisWithPose


class DetectorNode(Node):
    def __init__(self):
        super().__init__("defect_detector")
        p = self.declare_parameter
        p("project_root", str(Path.home() / "drone-inspection"))
        p("weights", "models/best.engine")          # .pt / .onnx / .engine
        p("anomaly_model", "models/patchcore.pt")    # '' to disable the anomaly branch
        p("image_topic", "/camera/image_raw")
        p("gps_topic", "/gps/fix")
        p("imgsz", 640)
        p("conf_low", 0.05)
        p("conf_high", 0.25)
        p("log_dir", str(Path.home() / "inspection_logs"))
        g = lambda n: self.get_parameter(n).value

        root = Path(g("project_root"))
        sys.path.insert(0, str(root / "src"))
        from anomaly import load_anomaly_model  # noqa: E402  (project code)
        from hybrid import hybrid_predict  # noqa: E402
        from ultralytics import YOLO

        self.hybrid_predict = hybrid_predict
        self.yolo = YOLO(str(root / g("weights")), task="detect")
        am = g("anomaly_model")
        self.anomaly = load_anomaly_model(str(root / am)) if am else None
        self.imgsz, self.cl, self.ch = g("imgsz"), g("conf_low"), g("conf_high")

        self.bridge, self.busy, self.frame_id, self.fix = CvBridge(), False, 0, None
        qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT, history=HistoryPolicy.KEEP_LAST)
        self.create_subscription(Image, g("image_topic"), self.on_image, qos)
        self.create_subscription(NavSatFix, g("gps_topic"), lambda m: setattr(self, "fix", m), 10)
        self.pub_det = self.create_publisher(Detection2DArray, "/inspection/detections", 10)
        self.pub_img = self.create_publisher(Image, "/inspection/annotated", 1)
        self.pub_lat = self.create_publisher(Float32, "/inspection/latency_ms", 10)

        self.log_dir = Path(g("log_dir")); (self.log_dir / "frames").mkdir(parents=True, exist_ok=True)
        self.csv_f = open(self.log_dir / f"detections_{datetime.now():%Y%m%d_%H%M%S}.csv", "w", newline="")
        self.csv = csv.writer(self.csv_f)
        self.csv.writerow(["frame", "stamp", "lat", "lon", "alt", "cls", "conf", "anomaly", "source", "x1", "y1", "x2", "y2", "latency_ms"])
        self.lat_hist, self.dropped = [], 0
        self.create_timer(5.0, self.report)
        self.get_logger().info(f"Detector ready: {g('weights')} | anomaly={'on' if self.anomaly else 'off'} | topic {g('image_topic')}")

    def on_image(self, msg: Image):
        if self.busy:
            self.dropped += 1
            return
        self.busy = True
        try:
            t0 = time.perf_counter()
            img = self.bridge.imgmsg_to_cv2(msg, "bgr8")
            dets = self.hybrid_predict(self.yolo, self.anomaly, img, self.imgsz, self.cl, self.ch)
            ms = 1000 * (time.perf_counter() - t0)
            self.lat_hist.append(ms); self.pub_lat.publish(Float32(data=ms))
            self.publish(msg, img, dets, ms)
            self.frame_id += 1
        finally:
            self.busy = False

    def publish(self, msg, img, dets, ms):
        arr = Detection2DArray(header=msg.header)
        fix = self.fix
        for d in dets:
            x1, y1, x2, y2 = d["box"]
            det = Detection2D(header=msg.header)
            det.bbox.center.position.x, det.bbox.center.position.y = (x1 + x2) / 2, (y1 + y2) / 2
            det.bbox.size_x, det.bbox.size_y = x2 - x1, y2 - y1
            h = ObjectHypothesisWithPose(); h.hypothesis.class_id = d["cls"]; h.hypothesis.score = d["conf"]
            det.results.append(h); arr.detections.append(det)
            colour = (0, 165, 255) if d["source"] == "anomaly" else (0, 0, 255)
            cv2.rectangle(img, (int(x1), int(y1)), (int(x2), int(y2)), colour, 2)
            cv2.putText(img, f"{d['cls']} {d['conf']:.2f}", (int(x1), max(15, int(y1) - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, colour, 2)
            self.csv.writerow([self.frame_id, f"{msg.header.stamp.sec}.{msg.header.stamp.nanosec:09d}",
                               fix.latitude if fix else "", fix.longitude if fix else "", fix.altitude if fix else "",
                               d["cls"], f"{d['conf']:.3f}", "" if d["anomaly"] is None else f"{d['anomaly']:.4f}",
                               d["source"], *(f"{v:.1f}" for v in d["box"]), f"{ms:.1f}"])
        cv2.putText(img, f"{ms:.0f} ms", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        self.pub_det.publish(arr)
        self.pub_img.publish(self.bridge.cv2_to_imgmsg(img, "bgr8", header=msg.header))
        if dets:
            cv2.imwrite(str(self.log_dir / "frames" / f"{self.frame_id:06d}.jpg"), img)

    def report(self):
        if self.lat_hist:
            import numpy as np
            a = np.array(self.lat_hist[-200:])
            self.get_logger().info(f"frames {self.frame_id} | mean {a.mean():.0f} ms | p95 {np.percentile(a, 95):.0f} ms | "
                                   f"dropped {self.dropped}")
        self.csv_f.flush()

    def destroy_node(self):
        self.csv_f.close()
        super().destroy_node()


def main():
    rclpy.init()
    node = DetectorNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()

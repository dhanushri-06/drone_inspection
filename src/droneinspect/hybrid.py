"""HybridDetector = YOLOv8 (any format: .pt / .onnx / .engine) + optional anomaly model + fusion.

Used by the evaluation script AND by the ROS 2 node, so what you measure is what you fly.
Heavy imports (ultralytics, torch) are done lazily so `droneinspect.fusion` stays light.
"""
from __future__ import annotations

import time

import cv2
import numpy as np

from .fusion import Detection, FusionConfig, fuse

PALETTE = [(0, 0, 255), (0, 165, 255), (0, 255, 255), (255, 0, 255), (255, 128, 0), (0, 255, 0)]


class HybridDetector:
    def __init__(self, weights: str, class_names: list[str], rare_classes: list[str] | None = None,
                 anomaly_path: str | None = None, fusion: FusionConfig | None = None,
                 imgsz: int = 640, device: str = "cuda", anomaly_size: int = 512):
        from ultralytics import YOLO

        self.names = class_names
        self.rare_ids = {class_names.index(c) for c in (rare_classes or [])}
        self.cfg = fusion or FusionConfig()
        self.imgsz, self.device, self.anomaly_size = imgsz, device, anomaly_size
        self.yolo = YOLO(weights, task="detect")
        self.anomaly = None
        if anomaly_path:
            from .anomaly.models import load_anomaly
            self.anomaly = load_anomaly(anomaly_path, device)

    # ---- individual stages (the eval script calls these separately) ----
    def raw_yolo(self, frame: np.ndarray) -> list[Detection]:
        r = self.yolo.predict(frame, conf=self.cfg.yolo_conf_floor, imgsz=self.imgsz,
                              device=self.device, verbose=False)[0]
        out = []
        if r.boxes is not None and len(r.boxes):
            for (x1, y1, x2, y2), c, k in zip(r.boxes.xyxy.cpu().numpy(),
                                              r.boxes.conf.cpu().numpy(),
                                              r.boxes.cls.cpu().numpy().astype(int)):
                out.append(Detection(int(k), self.names[int(k)], float(c),
                                     (float(x1), float(y1), float(x2), float(y2))))
        return out

    def anomaly_map(self, frame: np.ndarray) -> np.ndarray | None:
        """Normalised anomaly map resized to the FRAME size (so boxes and map share coordinates)."""
        if self.anomaly is None:
            return None
        m = self.anomaly.predict(frame, self.anomaly_size)
        return cv2.resize(m, (frame.shape[1], frame.shape[0]), interpolation=cv2.INTER_LINEAR)

    # ---- full pipeline ---------------------------------------------------
    def predict(self, frame: np.ndarray):
        """Returns (detections, anomaly_map_or_None, timings_ms)."""
        t0 = time.perf_counter()
        raw = self.raw_yolo(frame)
        t1 = time.perf_counter()
        amap = self.anomaly_map(frame)
        t2 = time.perf_counter()
        dets = fuse(raw, amap, self.cfg, self.rare_ids)
        t3 = time.perf_counter()
        return dets, amap, {"yolo_ms": (t1 - t0) * 1e3, "anomaly_ms": (t2 - t1) * 1e3,
                            "fusion_ms": (t3 - t2) * 1e3, "total_ms": (t3 - t0) * 1e3}

    @staticmethod
    def draw(frame: np.ndarray, dets: list[Detection], amap: np.ndarray | None = None) -> np.ndarray:
        img = frame.copy()
        if amap is not None:                                 # translucent heat-map overlay
            heat = cv2.applyColorMap((amap * 255).astype(np.uint8), cv2.COLORMAP_JET)
            img = cv2.addWeighted(img, 0.7, heat, 0.3, 0)
        for d in dets:
            col = (255, 255, 255) if d.cls_id < 0 else PALETTE[d.cls_id % len(PALETTE)]
            x1, y1, x2, y2 = map(int, d.box)
            cv2.rectangle(img, (x1, y1), (x2, y2), col, 2)
            tag = f"{d.name} {d.score:.2f}" + (" ?" if d.needs_review else "")
            cv2.putText(img, tag, (x1, max(15, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 2)
        return img

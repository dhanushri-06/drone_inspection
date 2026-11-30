"""Fusion of YOLO detections with an anomaly heat-map  (pure numpy + cv2, no torch).

Idea (Objective 3):
  1. YOLO runs at a LOW confidence so rare-class candidates are not thrown away early.
  2. Common classes still need `base_conf`.
  3. Rare classes are accepted at `rare_conf` if the anomaly map ALSO fires inside the box
     -> recovers rare defects the detector is unsure about, with few extra false alarms.
  4. Anomalous regions that no detection explains are emitted as `unknown_anomaly`
     -> catches novel failure modes (Section 3.3 of the proposal).
  5. Uncertainty heuristic: if YOLO confidence and anomaly score disagree strongly, the
     detection is flagged `needs_review` for a human engineer.

NOTE: this is *late fusion* of two separately trained models, not a jointly trained network.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field

import cv2
import numpy as np


@dataclass
class FusionConfig:
    base_conf: float = 0.25
    rare_conf: float = 0.10
    anomaly_confirm: float = 0.50
    alpha: float = 0.6
    review_disagreement: float = 0.35
    novel_threshold: float = 0.50
    novel_min_area: int = 600
    box_pad: float = 0.10

    @classmethod
    def from_dict(cls, d: dict) -> "FusionConfig":
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})

    @property
    def yolo_conf_floor(self) -> float:
        """The confidence YOLO must be run at so nothing needed by fusion is lost."""
        return min(self.base_conf, self.rare_conf)


@dataclass
class Detection:
    cls_id: int
    name: str
    conf: float
    box: tuple[float, float, float, float]       # x1, y1, x2, y2 in frame pixels
    anomaly: float = 0.0                         # 0..1 (0.5 == calibrated threshold)
    score: float = 0.0                           # fused score
    source: str = "yolo"                         # yolo | yolo+anomaly | anomaly_only
    needs_review: bool = False

    def to_dict(self) -> dict:
        d = asdict(self)
        d["box"] = [round(float(v), 1) for v in self.box]
        return d


def box_anomaly(amap: np.ndarray, box, pad: float = 0.1, q: float = 95.0) -> float:
    """Robust anomaly level inside a (slightly padded) box: the q-th percentile of the map."""
    H, W = amap.shape
    x1, y1, x2, y2 = box
    bw, bh = x2 - x1, y2 - y1
    xa, xb = int(max(0, np.floor(x1 - pad * bw))), int(min(W, np.ceil(x2 + pad * bw)))
    ya, yb = int(max(0, np.floor(y1 - pad * bh))), int(min(H, np.ceil(y2 + pad * bh)))
    if xb <= xa or yb <= ya:
        return 0.0
    return float(np.percentile(amap[ya:yb, xa:xb], q))


def novel_regions(amap: np.ndarray, kept: list[Detection], cfg: FusionConfig) -> list[Detection]:
    mask = (amap >= cfg.novel_threshold).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    n, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    out = []
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        if area < cfg.novel_min_area:
            continue
        covered = 0.0
        for d in kept:  # fraction of this region already explained by a detection
            ix = max(0, min(x + w, d.box[2]) - max(x, d.box[0]))
            iy = max(0, min(y + h, d.box[3]) - max(y, d.box[1]))
            covered = max(covered, ix * iy / float(w * h))
        if covered > 0.30:
            continue
        a = float(amap[y:y + h, x:x + w].max())
        out.append(Detection(-1, "unknown_anomaly", a, (x, y, x + w, y + h),
                             anomaly=a, score=a, source="anomaly_only", needs_review=True))
    return out


def fuse(raw: list[Detection], amap: np.ndarray | None, cfg: FusionConfig,
         rare_ids: set[int], with_novel: bool = True) -> list[Detection]:
    """raw = YOLO detections produced at cfg.yolo_conf_floor. amap = normalised map at FRAME size."""
    kept: list[Detection] = []
    for d in raw:
        if amap is None:                                   # baseline behaviour
            if d.conf >= cfg.base_conf:
                kept.append(Detection(**{**d.__dict__, "score": d.conf}))
            continue
        a = box_anomaly(amap, d.box, cfg.box_pad)
        accept = d.conf >= cfg.base_conf or (
            d.cls_id in rare_ids and d.conf >= cfg.rare_conf and a >= cfg.anomaly_confirm)
        if not accept:
            continue
        kept.append(Detection(
            cls_id=d.cls_id, name=d.name, conf=d.conf, box=d.box, anomaly=a,
            score=cfg.alpha * d.conf + (1 - cfg.alpha) * a,
            source="yolo+anomaly" if a >= cfg.anomaly_confirm else "yolo",
            needs_review=abs(d.conf - a) > cfg.review_disagreement))
    if amap is not None and with_novel:
        kept += novel_regions(amap, kept, cfg)
    return sorted(kept, key=lambda d: -d.score)

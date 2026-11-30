"""The hybrid detector = YOLO (known defects) + anomaly model (unknown / rare defects).

Fusion rule (explain this in your Method chapter and on a viva slide):

  1. YOLO runs at a LOW confidence floor (conf_low, e.g. 0.05) so it proposes everything.
  2. The image is cut into tiles; the anomaly model scores every tile.
  3. A YOLO box is KEPT if
         conf >= conf_high                                   (confident detection), or
         conf_low <= conf < conf_high  AND  its tile is anomalous  (uncertain, but the
                                                               anomaly model agrees)
     -> this "uncertainty-aware" rescue is what raises recall on rare classes.
  4. An anomalous tile that no kept YOLO box overlaps becomes a new box with class
     'unknown_anomaly' -> catches defect types YOLO was never trained on.
"""
from __future__ import annotations

import numpy as np

UNKNOWN = "unknown_anomaly"


def tile_boxes(W, H, tile, overlap=0.25):
    step = max(1, int(tile * (1 - overlap)))
    xs = list(range(0, max(W - tile, 0) + 1, step)) or [0]
    ys = list(range(0, max(H - tile, 0) + 1, step)) or [0]
    if xs[-1] + tile < W: xs.append(W - tile)
    if ys[-1] + tile < H: ys.append(H - tile)
    return [(max(0, x), max(0, y), min(W, x + tile), min(H, y + tile)) for y in ys for x in xs]


def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter + 1e-9)


def overlap_frac(box, tile):
    """fraction of `box` lying inside `tile`"""
    ix = max(0, min(box[2], tile[2]) - max(box[0], tile[0])); iy = max(0, min(box[3], tile[3]) - max(box[1], tile[1]))
    return ix * iy / ((box[2] - box[0]) * (box[3] - box[1]) + 1e-9)


def hybrid_predict(yolo, anomaly, img, imgsz=1024, conf_low=0.05, conf_high=0.25, tile=None,
                   use_anomaly=True, add_unknown=True, thr_scale=1.0, rescue_iou=0.3):
    """Returns a list of dicts: box (x1,y1,x2,y2 px), cls (name), conf, anomaly, source."""
    H, W = img.shape[:2]
    r = yolo.predict(img, imgsz=imgsz, conf=conf_low, verbose=False)[0]
    dets = [dict(box=tuple(map(float, b)), cls=r.names[int(c)], conf=float(s))
            for b, c, s in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.cls.cpu().numpy(), r.boxes.conf.cpu().numpy())]
    if not use_anomaly or anomaly is None:
        return [dict(d, anomaly=None, source="yolo") for d in dets if d["conf"] >= conf_high]

    tile = tile or max(64, min(W, H) // 3)
    tiles = tile_boxes(W, H, tile)
    scores, _ = anomaly.score([img[y1:y2, x1:x2] for x1, y1, x2, y2 in tiles])
    thr = anomaly.threshold * thr_scale  # >1 = fewer false alarms, <1 = more recall (tune on val)
    out = []
    for d in sorted(dets, key=lambda d: -d["conf"]):
        # anomaly score of a box = max score over the tiles that hold most of it
        a = max((s for t, s in zip(tiles, scores) if overlap_frac(d["box"], t) > 0.5), default=float(scores.max()))
        if d["conf"] >= conf_high:
            out.append(dict(d, anomaly=float(a), source="yolo"))
        elif a >= thr and not any(iou(d["box"], o["box"]) > rescue_iou for o in out):
            # rescued box must not duplicate a box we already kept (class-agnostic suppression)
            out.append(dict(d, anomaly=float(a), source="yolo+anomaly"))
    if add_unknown:
        for t, s in zip(tiles, scores):
            if s >= thr and not any(overlap_frac(o["box"], t) > 0.3 or iou(o["box"], t) > 0.1 for o in out):
                out.append(dict(box=tuple(map(float, t)), cls=UNKNOWN, conf=float(min(1.0, s / (2 * thr))),
                                anomaly=float(s), source="anomaly"))
    return out

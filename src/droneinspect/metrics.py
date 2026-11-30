"""Detection metrics (precision / recall / F1 at a fixed IoU) -- pure numpy, no torch needed.

Used to compare *baseline YOLO* vs *hybrid YOLO + anomaly* on the same images, which is how
Objective 3 (">= 5 percentage-point recall gain on rare classes") is measured.
"""
from __future__ import annotations

import numpy as np


def iou_xyxy(a, b) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


class DetectionCounter:
    """Accumulates TP / FP / FN per class over many images.

    preds: list of (cls, conf, x1, y1, x2, y2)   -- cls == -1 means "unknown anomaly"
    gts:   list of (cls, x1, y1, x2, y2)
    class_aware=False ignores class labels when matching (did we *find* the defect at all?).
    Slot index `n_classes` collects false positives of unknown-class predictions.
    """

    def __init__(self, n_classes: int, iou_thr: float = 0.5, class_aware: bool = True):
        self.n, self.iou_thr, self.class_aware = n_classes, iou_thr, class_aware
        self.tp = np.zeros(n_classes + 1, dtype=int)
        self.fp = np.zeros(n_classes + 1, dtype=int)
        self.fn = np.zeros(n_classes + 1, dtype=int)

    def update(self, preds, gts) -> None:
        matched: set[int] = set()
        for p in sorted(preds, key=lambda t: -t[1]):
            best, best_iou = -1, self.iou_thr
            for j, g in enumerate(gts):
                if j in matched or (self.class_aware and g[0] != p[0]):
                    continue
                v = iou_xyxy(p[2:6], g[1:5])
                if v >= best_iou:
                    best, best_iou = j, v
            if best >= 0:
                matched.add(best)
                self.tp[gts[best][0]] += 1
            else:
                self.fp[p[0] if 0 <= p[0] < self.n else self.n] += 1
        for j, g in enumerate(gts):
            if j not in matched:
                self.fn[g[0]] += 1

    @staticmethod
    def _prf(tp, fp, fn):
        p = tp / (tp + fp) if tp + fp else 0.0
        r = tp / (tp + fn) if tp + fn else 0.0
        f = 2 * p * r / (p + r) if p + r else 0.0
        return {"tp": int(tp), "fp": int(fp), "fn": int(fn),
                "precision": p, "recall": r, "f1": f}

    def per_class(self, names: list[str]) -> dict:
        return {names[i]: self._prf(self.tp[i], self.fp[i], self.fn[i]) for i in range(self.n)}

    def micro(self) -> dict:
        return self._prf(self.tp.sum(), self.fp.sum(), self.fn[: self.n].sum())

    def macro_recall(self, class_ids: list[int]) -> float:
        """Mean recall over a subset of classes (e.g. the rare ones). Classes with no GT are skipped."""
        vals = [self.tp[i] / (self.tp[i] + self.fn[i]) for i in class_ids if self.tp[i] + self.fn[i] > 0]
        return float(np.mean(vals)) if vals else 0.0

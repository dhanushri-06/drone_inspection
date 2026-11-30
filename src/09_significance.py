"""Phase 7 — is model A really better than model B? (statistical rigour for Chapter 5)

A 1-2 point mAP difference on one test set can be noise. This script:
  * runs both models on the TEST split at a fixed confidence threshold,
  * bootstraps over images (2,000 resamples) -> 95% confidence interval for the
    difference in precision, recall and F1,
  * runs McNemar's test on "was this ground-truth defect found?" (paired, per box).

    python src/09_significance.py --a runs/detect/baseline_v8m/weights/best.pt \
        --b runs/detect/rtdetr_l/weights/best.pt --names YOLOv8m RT-DETR-l

Report it as e.g. "F1 difference +0.031 (95% CI 0.012 to 0.050), McNemar p = 0.004".
If the CI crosses 0, say the models are not significantly different — that's a valid finding.
"""
import argparse
from pathlib import Path

import cv2
import numpy as np
import yaml
from scipy.stats import binomtest
from tqdm import tqdm

from common import ROOT, label_path_for, list_images, read_yolo_labels
from hybrid import iou


def run(model, img, imgsz, conf):
    r = model.predict(img, imgsz=imgsz, conf=conf, verbose=False)[0]
    return list(zip(r.boxes.xyxy.cpu().numpy().tolist(), r.boxes.cls.cpu().numpy().astype(int).tolist()))


def evaluate(gts, preds):
    used, found = set(), []
    for gc, gb in gts:
        best, bj = 0.5, None
        for j, (pb, pc) in enumerate(preds):
            if j not in used and pc == gc and iou(gb, pb) >= best:
                best, bj = iou(gb, pb), j
        if bj is not None:
            used.add(bj)
        found.append(bj is not None)
    tp = sum(found)
    return tp, len(preds) - tp, len(gts) - tp, found


def prf(tp, fp, fn):
    p = tp / max(tp + fp, 1); r = tp / max(tp + fn, 1)
    return np.array([p, r, 2 * p * r / max(p + r, 1e-9)])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True); ap.add_argument("--b", required=True)
    ap.add_argument("--names", nargs=2, default=["A", "B"])
    ap.add_argument("--data", default=str(ROOT / "data" / "merged" / "data.yaml"))
    ap.add_argument("--split", default="test")
    ap.add_argument("--imgsz", type=int, default=1024)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--boot", type=int, default=2000)
    args = ap.parse_args()

    from ultralytics import RTDETR, YOLO
    load = lambda w: (RTDETR if "rtdetr" in w.lower() else YOLO)(w)
    ma, mb = load(args.a), load(args.b)
    d = yaml.safe_load(open(args.data))

    per_img, fa, fb = [], [], []
    for p in tqdm(list_images(Path(d["path"]) / d[args.split])):
        im = cv2.imread(str(p)); H, W = im.shape[:2]
        gts = [(c, ((x - w / 2) * W, (y - h / 2) * H, (x + w / 2) * W, (y + h / 2) * H))
               for c, x, y, w, h in read_yolo_labels(label_path_for(p))]
        ra = evaluate(gts, run(ma, im, args.imgsz, args.conf))
        rb = evaluate(gts, run(mb, im, args.imgsz, args.conf))
        per_img.append((ra[:3], rb[:3])); fa += ra[3]; fb += rb[3]

    A = np.array([x[0] for x in per_img]); B = np.array([x[1] for x in per_img])
    obs = prf(*B.sum(0)) - prf(*A.sum(0))
    rng = np.random.default_rng(0)
    diffs = []
    for _ in range(args.boot):
        i = rng.integers(0, len(A), len(A))
        diffs.append(prf(*B[i].sum(0)) - prf(*A[i].sum(0)))
    lo, hi = np.percentile(diffs, [2.5, 97.5], axis=0)

    fa, fb = np.array(fa), np.array(fb)
    b_only, a_only = int((fb & ~fa).sum()), int((fa & ~fb).sum())
    p_mc = binomtest(b_only, b_only + a_only, 0.5).pvalue if b_only + a_only else 1.0

    na, nb = args.names
    print(f"\n{na}: P/R/F1 = {np.round(prf(*A.sum(0)), 3)}")
    print(f"{nb}: P/R/F1 = {np.round(prf(*B.sum(0)), 3)}")
    for k, name in enumerate(["precision", "recall", "F1"]):
        print(f"  {nb} - {na} {name:<9}: {obs[k]:+.3f}  (95% CI {lo[k]:+.3f} to {hi[k]:+.3f})")
    print(f"McNemar (exact) on {len(fa)} GT boxes: {nb}-only found {b_only}, {na}-only found {a_only}, p = {p_mc:.4f}")


if __name__ == "__main__":
    main()

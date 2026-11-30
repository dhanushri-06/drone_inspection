"""Phase 4 — measure Objective 3: recall on RARE classes, baseline vs hybrid.

    python src/07_hybrid_eval.py --weights runs/detect/baseline_v8m/weights/best.pt \
        --anomaly models/patchcore.pt --split test --imgsz 1024

Writes results/hybrid/recall_comparison.csv and prints the percentage-point change.

Two recall numbers per class (report both, and say which one Objective 3 uses):
  class-aware   : GT box matched (IoU>=0.5) by a box of the SAME class
  defect-found  : GT box matched by ANY kept box incl. 'unknown_anomaly' (IoU>=iou_any)
                  -> "did the drone flag this spot for an engineer to look at?"
Plus false positives per image, so the examiner can see the precision cost.

Tuning recipe (do it on --split val, then report the chosen setting on test ONCE):
  for s in 1.0 1.2 1.5 2.0; do python src/07_hybrid_eval.py ... --split val --thr-scale $s; done
  pick the setting with >= +5pp rare recall and the fewest false positives / image.

--make-normal-crops DIR : also saves defect-free crops (tiles with no GT box) from the TRAIN split,
                          extra 'normal' data for 06_train_anomaly.py that matches your domain.
"""
import argparse
from collections import defaultdict
from pathlib import Path

import cv2
import pandas as pd
import yaml
from tqdm import tqdm

from anomaly import load_anomaly_model
from common import ROOT, label_path_for, list_images, load_classes, read_yolo_labels
from hybrid import UNKNOWN, hybrid_predict, iou, tile_boxes


def gt_boxes(img_path, W, H, names):
    return [(names[c], ((x - w / 2) * W, (y - h / 2) * H, (x + w / 2) * W, (y + h / 2) * H))
            for c, x, y, w, h in read_yolo_labels(label_path_for(img_path))]


def match(gts, preds, class_aware, thr):
    used, hit = set(), [False] * len(gts)
    for i, (gc, gb) in enumerate(gts):
        best, bj = thr, None
        for j, p in enumerate(preds):
            if j in used or (class_aware and p["cls"] != gc):
                continue
            v = iou(gb, p["box"])
            if v >= best:
                best, bj = v, j
        if bj is not None:
            used.add(bj); hit[i] = True
    return hit, len(preds) - len(used)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--anomaly", help="anomaly model .pt (not needed with --make-normal-crops)")
    ap.add_argument("--data", default=str(ROOT / "data" / "merged" / "data.yaml"))
    ap.add_argument("--split", default="val", help="tune conf_low/conf_high on val, report on test")
    ap.add_argument("--imgsz", type=int, default=1024)
    ap.add_argument("--conf-low", type=float, default=0.05)
    ap.add_argument("--conf-high", type=float, default=0.25)
    ap.add_argument("--thr-scale", type=float, default=1.0, help="multiply anomaly threshold; sweep on val")
    ap.add_argument("--iou-any", type=float, default=0.1)
    ap.add_argument("--make-normal-crops")
    ap.add_argument("--no-pretrained", action="store_true")
    args = ap.parse_args()

    from ultralytics import YOLO

    d = yaml.safe_load(open(args.data))
    names = d["names"]
    rare = {names[i] for i in load_classes()["rare_classes"]}
    yolo = YOLO(args.weights)
    if args.make_normal_crops:
        out = Path(args.make_normal_crops); out.mkdir(parents=True, exist_ok=True); n = 0
        for p in tqdm(list_images(Path(d["path"]) / d["train"]), desc="normal crops"):
            im = cv2.imread(str(p)); H, W = im.shape[:2]
            g = [b for _, b in gt_boxes(p, W, H, names)]
            for t in tile_boxes(W, H, max(64, min(W, H) // 3), 0.0):
                if all(iou(t, b) == 0 for b in g):
                    cv2.imwrite(str(out / f"{p.stem}_{t[0]}_{t[1]}.jpg"), im[t[1]:t[3], t[0]:t[2]]); n += 1
        print(f"wrote {n} normal crops to {out}")
        return

    anom = load_anomaly_model(args.anomaly, pretrained=not args.no_pretrained)

    stats = {m: defaultdict(lambda: [0, 0, 0]) for m in ["baseline", "hybrid"]}  # cls -> [n, hit_cls, hit_any]
    fps = {"baseline": 0, "hybrid": 0}
    imgs = list_images(Path(d["path"]) / d[args.split])
    for p in tqdm(imgs, desc=f"eval {args.split}"):
        im = cv2.imread(str(p)); H, W = im.shape[:2]
        gts = gt_boxes(p, W, H, names)
        runs = {
            "baseline": hybrid_predict(yolo, None, im, args.imgsz, args.conf_low, args.conf_high, use_anomaly=False),
            "hybrid": hybrid_predict(yolo, anom, im, args.imgsz, args.conf_low, args.conf_high, thr_scale=args.thr_scale),
        }
        for m, preds in runs.items():
            hit_c, fp = match(gts, preds, True, 0.5)
            hit_a, _ = match(gts, preds, False, args.iou_any)
            fps[m] += fp
            for (gc, _), hc, ha in zip(gts, hit_c, hit_a):
                s = stats[m][gc]; s[0] += 1; s[1] += hc; s[2] += ha

    rows = []
    for c in sorted(stats["baseline"]):
        b, h = stats["baseline"][c], stats["hybrid"][c]
        rows.append(dict(cls=c, rare=c in rare, n_gt=b[0],
                         recall_baseline=b[1] / b[0], recall_hybrid=h[1] / h[0],
                         found_baseline=b[2] / b[0], found_hybrid=h[2] / h[0]))
    df = pd.DataFrame(rows)
    df["delta_pp"] = 100 * (df.recall_hybrid - df.recall_baseline)
    df["found_delta_pp"] = 100 * (df.found_hybrid - df.found_baseline)
    out = ROOT / "results" / "hybrid"; out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / f"recall_comparison_{args.split}.csv", index=False)
    print(df.round(3).to_string(index=False))
    r = df[df.rare]
    if len(r):
        w = r.n_gt / r.n_gt.sum()
        print(f"\nRARE classes {sorted(rare)}: class-aware recall change = {(w * r.delta_pp).sum():+.1f} pp, "
              f"defect-found change = {(w * r.found_delta_pp).sum():+.1f} pp   (Objective 3 target: >= +5 pp)")
    print(f"False positives / image: baseline {fps['baseline'] / len(imgs):.2f}  hybrid {fps['hybrid'] / len(imgs):.2f}")


if __name__ == "__main__":
    main()

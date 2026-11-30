"""STEP 6 - baseline vs hybrid (YOLO + anomaly) on the same images (Objective 3).

  python scripts/06_eval_hybrid.py --weights runs/baseline_yolov8m/weights/best.pt \
        --anomaly models/anomaly_patchcore.pt --split val

TUNE fusion thresholds on --split val, then report ONCE on --split test (never tune on test).
Reports per-class recall, the rare-class macro-recall gain in percentage points, and false positives.
"""
import argparse
import json

import cv2
from tqdm import tqdm

from droneinspect.fusion import FusionConfig, fuse
from droneinspect.hybrid import HybridDetector
from droneinspect.metrics import DetectionCounter
from droneinspect.utils import list_images, load_config, resolve


def load_gt(label_path, W, H):
    gts = []
    if label_path.exists():
        for l in label_path.read_text().splitlines():
            if not l.strip():
                continue
            c, xc, yc, w, h = l.split()[:5]
            xc, yc, w, h = float(xc) * W, float(yc) * H, float(w) * W, float(h) * H
            gts.append((int(c), xc - w / 2, yc - h / 2, xc + w / 2, yc + h / 2))
    return gts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--anomaly", required=True)
    ap.add_argument("--split", default="val", choices=["val", "test"])
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--limit", type=int, default=0, help="debug: only first N images")
    args = ap.parse_args()

    cfg = load_config(); names = cfg["classes"]
    fcfg = FusionConfig.from_dict(cfg["fusion"])
    det = HybridDetector(args.weights, names, cfg["rare_classes"], args.anomaly, fcfg,
                         device=args.device, anomaly_size=cfg["anomaly"]["infer_size"])
    rare_ids = [names.index(c) for c in cfg["rare_classes"]]

    root = resolve(cfg["paths"]["yolo_dataset"])
    imgs = list_images(root / "images" / args.split)
    imgs = imgs[: args.limit] if args.limit else imgs

    base = DetectionCounter(len(names)); hyb = DetectionCounter(len(names))
    base_any = DetectionCounter(len(names), class_aware=False)
    hyb_any = DetectionCounter(len(names), class_aware=False)

    for p in tqdm(imgs):
        frame = cv2.imread(str(p))
        if frame is None:
            continue
        H, W = frame.shape[:2]
        gts = load_gt(root / "labels" / args.split / f"{p.stem}.txt", W, H)
        raw = det.raw_yolo(frame)                      # YOLO is run ONCE, at the low-confidence floor
        amap = det.anomaly_map(frame)
        b = fuse(raw, None, fcfg, set(rare_ids))
        h = fuse(raw, amap, fcfg, set(rare_ids))
        to_t = lambda ds: [(d.cls_id, d.conf, *d.box) for d in ds]
        base.update(to_t(b), gts); hyb.update(to_t([d for d in h if d.cls_id >= 0]), gts)
        base_any.update(to_t(b), gts); hyb_any.update(to_t(h), gts)   # 'unknown' regions count here

    r_base, r_hyb = base.macro_recall(rare_ids), hyb.macro_recall(rare_ids)
    gain_pp = (r_hyb - r_base) * 100
    report = {
        "split": args.split, "fusion": fcfg.__dict__,
        "baseline": {"micro": base.micro(), "per_class": base.per_class(names)},
        "hybrid": {"micro": hyb.micro(), "per_class": hyb.per_class(names)},
        "class_agnostic": {"baseline": base_any.micro(), "hybrid": hyb_any.micro()},
        "rare_classes": cfg["rare_classes"],
        "rare_macro_recall": {"baseline": r_base, "hybrid": r_hyb, "gain_pp": gain_pp},
    }
    out = resolve(cfg["paths"]["reports"]); out.mkdir(exist_ok=True)
    (out / f"hybrid_eval_{args.split}.json").write_text(json.dumps(report, indent=2))

    print(f"\nRare-class macro recall   baseline {r_base:.3f}  ->  hybrid {r_hyb:.3f}   ({gain_pp:+.1f} pp)")
    print(f"Micro precision/recall    baseline {base.micro()['precision']:.3f}/{base.micro()['recall']:.3f}"
          f"   hybrid {hyb.micro()['precision']:.3f}/{hyb.micro()['recall']:.3f}")
    print(f"Objective 3 (>= +5 pp on rare classes): {'MET' if gain_pp >= 5 else 'NOT MET - tune fusion thresholds on val'}")


if __name__ == "__main__":
    main()

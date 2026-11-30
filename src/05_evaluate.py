"""Phase 3/7 — evaluate one or more trained models on the held-out TEST split.

Reports exactly the metrics Objective 6 asks for: precision, recall, F1,
mAP@0.5, mAP@0.5:0.95 (overall and per class) and inference speed.

    python src/05_evaluate.py \
        --weights runs/detect/baseline_v8m/weights/best.pt runs/detect/v8m_oversample/weights/best.pt \
        --labels  baseline oversample --imgsz 1024

Only touch the TEST split at the very end of a phase — tune everything on VAL.
Writes results/eval/overall.csv and results/eval/per_class.csv (tables for your report).
"""
import argparse
from pathlib import Path

import pandas as pd

from common import ROOT


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", nargs="+", required=True)
    ap.add_argument("--labels", nargs="+")
    ap.add_argument("--data", default=str(ROOT / "data" / "merged" / "data.yaml"))
    ap.add_argument("--split", default="test")
    ap.add_argument("--imgsz", type=int, default=1024)
    ap.add_argument("--device", default=None)
    ap.add_argument("--out", default=str(ROOT / "results" / "eval"))
    args = ap.parse_args()
    labels = args.labels or [Path(w).parents[1].name for w in args.weights]
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)

    from ultralytics import RTDETR, YOLO

    overall, per_class = [], []
    for w, lab in zip(args.weights, labels):
        m = (RTDETR if "rtdetr" in w.lower() else YOLO)(w).val(data=args.data, split=args.split, imgsz=args.imgsz, device=args.device,
                        plots=True, name=f"eval_{lab}", conf=0.001, iou=0.6)
        b = m.box
        p, r = float(b.mp), float(b.mr)
        overall.append(dict(model=lab, precision=p, recall=r, f1=2 * p * r / (p + r + 1e-9),
                            mAP50=float(b.map50), mAP50_95=float(b.map),
                            ms_per_img=sum(m.speed.values())))
        for i, c in enumerate(b.ap_class_index):
            pc, rc = float(b.p[i]), float(b.r[i])
            per_class.append(dict(model=lab, cls=m.names[int(c)], precision=pc, recall=rc,
                                  f1=2 * pc * rc / (pc + rc + 1e-9), mAP50=float(b.ap50[i]), mAP50_95=float(b.ap[i])))

    o, pc = pd.DataFrame(overall), pd.DataFrame(per_class)
    o.to_csv(out / "overall.csv", index=False); pc.to_csv(out / "per_class.csv", index=False)
    pd.set_option("display.width", 160)
    print("\n=== OVERALL (", args.split, ") ===\n", o.round(3).to_string(index=False))
    print("\n=== PER CLASS recall ===\n", pc.pivot(index="cls", columns="model", values="recall").round(3))
    print(f"\nSaved to {out}. Confusion matrices + PR curves are in runs/detect/eval_*/")


if __name__ == "__main__":
    main()

"""STEP 9 - final benchmark table (Phase 7 / Objective 6).

Compare your model against >= 2 other published detectors trained on the SAME split, e.g.
  python scripts/04_train_baseline.py --model yolov8s.pt  --name bench_yolov8s
  python scripts/04_train_baseline.py --model rtdetr-l.pt --name bench_rtdetr
then:
  python scripts/09_final_eval.py \
     --models "YOLOv8m (ours)=runs/baseline_yolov8m/weights/best.pt" \
              "YOLOv8s=runs/bench_yolov8s/weights/best.pt" \
              "RT-DETR-L=runs/bench_rtdetr/weights/best.pt"

Writes reports/final_results.md  (precision, recall, F1, mAP@0.5, mAP@0.5:0.95, ms/frame, FPS).
For the hybrid system's precision/recall/F1 use reports/hybrid_eval_test.json from step 6.
"""
import argparse

from ultralytics import YOLO

from droneinspect.utils import load_config, resolve


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True, help='"Name=path/to/weights.pt" ...')
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--device", default="0")
    args = ap.parse_args()
    cfg = load_config()
    data = str(resolve(cfg["paths"]["yolo_dataset"]) / "dataset.yaml")

    rows = []
    for spec in args.models:
        name, path = spec.split("=", 1)
        m = YOLO(path).val(data=data, split="test", imgsz=args.imgsz, batch=1,
                           device=args.device, verbose=False)
        p, r = float(m.box.mp), float(m.box.mr)
        f1 = 2 * p * r / (p + r) if p + r else 0.0
        ms = sum(m.speed.values())
        rows.append((name, p, r, f1, float(m.box.map50), float(m.box.map), ms, 1000 / ms))
        print(f"done: {name}")

    md = ["| Model | Precision | Recall | F1 | mAP@0.5 | mAP@0.5:0.95 | ms/frame | FPS |",
          "|---|---|---|---|---|---|---|---|"]
    md += [f"| {n} | {p:.3f} | {r:.3f} | {f:.3f} | {a:.3f} | {b:.3f} | {ms:.1f} | {fps:.1f} |"
           for n, p, r, f, a, b, ms, fps in rows]
    out = resolve(cfg["paths"]["reports"]); out.mkdir(exist_ok=True)
    (out / "final_results.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()

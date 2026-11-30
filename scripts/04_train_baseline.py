"""STEP 4 - train the baseline YOLOv8 model (Phase 3 / Objective 2) and log to MLflow.

  python scripts/04_train_baseline.py                       # YOLOv8-medium baseline
  python scripts/04_train_baseline.py --model yolov8s.pt --name bench_yolov8s     # benchmark
  python scripts/04_train_baseline.py --model rtdetr-l.pt --name bench_rtdetr     # benchmark

Target: mAP@0.5 >= 0.75 on the validation set.
"""
import argparse
import json
from pathlib import Path

import mlflow
from ultralytics import YOLO

from droneinspect.utils import load_config, resolve, set_seed


def per_class_recall(metrics, names) -> dict:
    return {names[int(i)]: float(r) for i, r in zip(metrics.box.ap_class_index, metrics.box.r)}


def main():
    cfg = load_config(); t = cfg["train"]
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=t["model"])
    ap.add_argument("--name", default="baseline_yolov8m")
    ap.add_argument("--epochs", type=int, default=t["epochs"])
    ap.add_argument("--imgsz", type=int, default=t["imgsz"])
    ap.add_argument("--batch", type=int, default=t["batch"])
    ap.add_argument("--device", default="0")
    args = ap.parse_args()

    set_seed(cfg["seed"])
    data = str(resolve(cfg["paths"]["yolo_dataset"]) / "dataset.yaml")
    mlflow.set_tracking_uri(f"sqlite:///{resolve('mlflow.db')}")
    mlflow.set_experiment("detector")

    with mlflow.start_run(run_name=args.name):
        mlflow.log_params({"model": args.model, "epochs": args.epochs, "imgsz": args.imgsz,
                           "batch": args.batch, "seed": cfg["seed"]})
        model = YOLO(args.model)
        model.train(
            data=data, epochs=args.epochs, imgsz=args.imgsz, batch=args.batch, device=args.device,
            seed=cfg["seed"], patience=t["patience"], cos_lr=True, project=str(resolve("runs")),
            name=args.name, exist_ok=True,
            # Augmentation suited to aerial inspection imagery:
            flipud=0.5, fliplr=0.5, degrees=10, hsv_h=0.015, hsv_s=0.5, hsv_v=0.4,   # photometric + geometric
            mosaic=1.0, mixup=0.1, close_mosaic=10, weight_decay=0.0005,
        )
        best = Path(model.trainer.save_dir) / "weights" / "best.pt"
        best_model = YOLO(str(best))
        report = {"weights": str(best)}
        for split in ["val", "test"]:
            m = best_model.val(data=data, split=split, imgsz=args.imgsz, batch=args.batch,
                               device=args.device, verbose=False)
            report[split] = {"mAP50": float(m.box.map50), "mAP50-95": float(m.box.map),
                             "precision": float(m.box.mp), "recall": float(m.box.mr),
                             "per_class_recall": per_class_recall(m, cfg["classes"])}
            mlflow.log_metrics({f"{split}_mAP50": report[split]["mAP50"],
                                f"{split}_mAP50_95": report[split]["mAP50-95"],
                                f"{split}_precision": report[split]["precision"],
                                f"{split}_recall": report[split]["recall"]})
            print(f"[{split}] mAP@0.5 = {report[split]['mAP50']:.3f}")
        mlflow.log_artifact(str(best))
        out = resolve(cfg["paths"]["reports"]); out.mkdir(exist_ok=True)
        (out / f"{args.name}.json").write_text(json.dumps(report, indent=2))
        ok = report["val"]["mAP50"] >= 0.75
        print(f"\nObjective 2 (val mAP@0.5 >= 0.75): {'MET' if ok else 'NOT MET - see error analysis tips in README'}")


if __name__ == "__main__":
    main()

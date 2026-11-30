"""Phase 3 — train the YOLOv8 baseline (Objective 2: mAP@0.5 >= 0.75 on val).

    # quick sanity run first (5 min) — proves the pipeline works end to end
    python src/04_train_baseline.py --model yolov8n.pt --epochs 3 --imgsz 640 --name smoke

    # the real baseline (on the HPC / Colab GPU)
    python src/04_train_baseline.py --model yolov8m.pt --epochs 150 --imgsz 1024 --batch 16 --name baseline_v8m

    # Phase 4 comparison: same thing + rare-class oversampling
    python src/04_train_baseline.py --model yolov8m.pt --epochs 150 --imgsz 1024 --oversample 3 --name v8m_oversample

    # Phase 7 benchmark methods trained on the SAME split (Objective 6: >= 2 published methods)
    python src/04_train_baseline.py --model rtdetr-l.pt --epochs 100 --imgsz 1024 --batch 8 --name rtdetr_l
    python src/04_train_baseline.py --model yolov5mu.pt --epochs 150 --imgsz 1024 --name yolov5m
    python src/04_train_baseline.py --model yolo11m.pt  --epochs 150 --imgsz 1024 --name yolo11m

Everything is logged to MLflow. Browse with:
    mlflow ui --backend-store-uri sqlite:///mlflow.db      -> http://127.0.0.1:5000
Weights end up in runs/detect/<name>/weights/best.pt
"""
import argparse
import os
from pathlib import Path

import yaml

from common import ROOT, label_path_for, list_images, load_classes, read_yolo_labels, set_seed


def make_oversampled_list(data_yaml: Path, factor: int, rare: list[int]) -> Path:
    """Writes a train list where every image containing a rare class appears `factor` times.
    Simple, transparent way of tackling class imbalance (explain it in the Method chapter)."""
    d = yaml.safe_load(open(data_yaml))
    base = Path(d["path"])
    lines = []
    for img in list_images(base / d["train"]):
        has_rare = any(c in rare for c, *_ in read_yolo_labels(label_path_for(img)))
        lines += [str(img.resolve())] * (factor if has_rare else 1)
    lst = base / f"train_oversample_x{factor}.txt"
    lst.write_text("\n".join(lines) + "\n")
    d["train"] = str(lst)
    new_yaml = base / f"data_oversample_x{factor}.yaml"
    yaml.safe_dump(d, open(new_yaml, "w"), sort_keys=False)
    print(f"Oversampled train list: {len(lines)} entries -> {new_yaml}")
    return new_yaml


def log_to_mlflow(args, model, metrics):
    """Params, per-epoch curves, final metrics and plots -> MLflow (`mlflow ui` to browse)."""
    import mlflow
    import pandas as pd

    mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", f"sqlite:///{ROOT / 'mlflow.db'}"))
    mlflow.set_experiment("drone-inspection")
    save_dir = Path(model.trainer.save_dir)
    with mlflow.start_run(run_name=args.name):
        mlflow.log_params({k: v for k, v in vars(args).items()})
        csv = save_dir / "results.csv"
        if csv.exists():
            df = pd.read_csv(csv); df.columns = [c.strip() for c in df.columns]
            for _, row in df.iterrows():
                mlflow.log_metrics({k.replace("(", "").replace(")", "").replace(":", "_"): float(v)
                                    for k, v in row.items() if k != "epoch"}, step=int(row["epoch"]))
        mlflow.log_metrics({"val_mAP50": float(metrics.box.map50), "val_mAP50_95": float(metrics.box.map),
                            "val_precision": float(metrics.box.mp), "val_recall": float(metrics.box.mr)})
        for f in list(save_dir.glob("*.png")) + list(save_dir.glob("*.jpg")) + [csv]:
            if f.exists():
                mlflow.log_artifact(str(f), "plots")
        mlflow.log_artifact(str(save_dir / "weights" / "best.pt"), "weights")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "data" / "merged" / "data.yaml"))
    ap.add_argument("--model", default="yolov8m.pt", help="yolov8n/s/m.pt (COCO-pretrained = transfer learning)")
    ap.add_argument("--epochs", type=int, default=150)
    ap.add_argument("--imgsz", type=int, default=1024, help="cracks are thin: larger input helps small objects")
    ap.add_argument("--batch", type=int, default=16, help="-1 = auto-fit to GPU memory")
    ap.add_argument("--oversample", type=int, default=1)
    ap.add_argument("--device", default=None, help="0, cpu, mps ...")
    ap.add_argument("--name", default="baseline")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    set_seed(args.seed)

    from ultralytics import RTDETR, YOLO, settings

    settings.update({"mlflow": False})  # we log to MLflow ourselves below (version-proof)

    data = Path(args.data)
    if args.oversample > 1:
        data = make_oversampled_list(data, args.oversample, load_classes()["rare_classes"])

    model = (RTDETR if "rtdetr" in args.model else YOLO)(args.model)
    model.train(
        data=str(data), epochs=args.epochs, imgsz=args.imgsz, batch=args.batch,
        device=args.device, name=args.name, seed=args.seed, deterministic=True,
        patience=30,                 # early stopping (risk register: overfitting)
        cos_lr=True, close_mosaic=10,
        # augmentation — geometric + photometric + mixup/copy-paste (Lit. review 3.4)
        degrees=10, flipud=0.5, fliplr=0.5, hsv_h=0.015, hsv_s=0.6, hsv_v=0.4,
        mosaic=1.0, mixup=0.15, copy_paste=0.1, scale=0.5,
        plots=True,
    )
    metrics = model.val(data=str(args.data), split="val", imgsz=args.imgsz, plots=True, name=f"{args.name}_val")
    log_to_mlflow(args, model, metrics)
    print(f"\nVAL mAP@0.5 = {metrics.box.map50:.3f}   mAP@0.5:0.95 = {metrics.box.map:.3f}   (target >= 0.75)")


if __name__ == "__main__":
    main()

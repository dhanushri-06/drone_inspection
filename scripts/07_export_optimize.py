"""STEP 7 - export + quantise for embedded deployment (Phase 5 / Objective 4).

  python scripts/07_export_optimize.py --weights best.pt --format onnx
  # Run the next ON THE JETSON itself (TensorRT engines are device-specific):
  python scripts/07_export_optimize.py --weights best.pt --format engine --int8
  python scripts/07_export_optimize.py --weights best.pt --format engine          # FP16

After export, the engine is re-validated on the TEST split so you can check accuracy loss.
"""
import argparse
import json
from pathlib import Path

from ultralytics import YOLO

from droneinspect.utils import load_config, resolve


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--format", choices=["onnx", "engine"], default="onnx")
    ap.add_argument("--int8", action="store_true", help="INT8 (needs calibration images from the dataset)")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--device", default="0")
    args = ap.parse_args()

    cfg = load_config()
    data = str(resolve(cfg["paths"]["yolo_dataset"]) / "dataset.yaml")
    model = YOLO(args.weights)

    kw = dict(format=args.format, imgsz=args.imgsz, batch=1, device=args.device)
    if args.format == "onnx":
        kw.update(simplify=True, opset=17)
    else:
        kw.update(half=not args.int8, int8=args.int8, workspace=4)
        if args.int8:
            kw.update(data=data, fraction=0.1)     # ~10% of train images used for INT8 calibration
    path = Path(model.export(**kw))
    print("Exported:", path)

    m = YOLO(str(path), task="detect").val(data=data, split="test", imgsz=args.imgsz,
                                           batch=1, device=args.device, verbose=False)
    res = {"file": str(path), "mAP50": float(m.box.map50), "mAP50-95": float(m.box.map),
           "speed_ms": m.speed}
    out = resolve(cfg["paths"]["reports"]); out.mkdir(exist_ok=True)
    (out / f"export_{path.stem}_{path.suffix.strip('.')}{'_int8' if args.int8 else ''}.json").write_text(
        json.dumps(res, indent=2))
    print(f"test mAP@0.5 after export: {res['mAP50']:.3f}  (Objective 4 needs >= 0.80)")


if __name__ == "__main__":
    main()

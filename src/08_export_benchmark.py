"""Phase 5 — export/optimise the detector and measure latency (Objective 4: < 100 ms/frame).

IMPORTANT hardware facts (put these in your report — examiners like that you checked):
  * Jetson Nano (Maxwell GPU, JetPack 4.6) does NOT support INT8 in TensorRT. Use FP16 there.
    INT8 is supported on Jetson Orin NX / Orin Nano / Xavier — run the INT8 experiment there.
  * A TensorRT .engine is tied to the GPU + TensorRT version that built it. Build it ON the Jetson,
    never copy an engine built on Colab/HPC.
  * On the Nano use the Docker image  ultralytics/ultralytics:latest-jetson-jetpack4

Run on any machine (ONNX + PyTorch comparison):
    python src/08_export_benchmark.py --weights runs/detect/baseline_v8m/weights/best.pt --formats pt onnx
On the Jetson (inside the Ultralytics docker):
    sudo nvpmodel -m 0 && sudo jetson_clocks          # max performance mode, document this!
    python src/08_export_benchmark.py --weights best.pt --formats pt engine_fp16          # Nano
    python src/08_export_benchmark.py --weights best.pt --formats pt engine_fp16 engine_int8  # Orin

For every format it reports: mean / p95 latency, FPS, and mAP@0.5 on the val split
(so you can show the speed-accuracy trade-off table + chart).
"""
import argparse
import json
import platform
import time
from pathlib import Path

import numpy as np

from common import ROOT, list_images


def bench(model, imgs, imgsz, warmup=10, runs=100):
    for i in range(warmup):
        model.predict(imgs[i % len(imgs)], imgsz=imgsz, verbose=False)
    t = []
    for i in range(runs):
        t0 = time.perf_counter()
        model.predict(imgs[i % len(imgs)], imgsz=imgsz, verbose=False)  # includes pre/post-processing = honest end-to-end
        t.append(1000 * (time.perf_counter() - t0))
    t = np.array(t)
    return dict(mean_ms=float(t.mean()), p95_ms=float(np.percentile(t, 95)), fps=float(1000 / t.mean()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--data", default=str(ROOT / "data" / "merged" / "data.yaml"))
    ap.add_argument("--formats", nargs="+", default=["pt", "onnx"],
                    choices=["pt", "onnx", "engine_fp32", "engine_fp16", "engine_int8", "openvino"])
    ap.add_argument("--imgsz", type=int, default=640, help="smaller input = faster; report the trade-off")
    ap.add_argument("--runs", type=int, default=100)
    ap.add_argument("--no-val", action="store_true")
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    import cv2
    import yaml
    from ultralytics import YOLO

    d = yaml.safe_load(open(args.data))
    imgs = [cv2.imread(str(p)) for p in list_images(Path(d["path"]) / d["val"])[:50]]

    results = []
    for fmt in args.formats:
        print(f"\n=== {fmt} ===")
        if fmt == "pt":
            path = args.weights
        elif fmt == "onnx":
            path = YOLO(args.weights).export(format="onnx", imgsz=args.imgsz, simplify=True, dynamic=False)
        elif fmt == "openvino":
            path = YOLO(args.weights).export(format="openvino", imgsz=args.imgsz, half=True)
        else:
            prec = fmt.split("_")[1]
            path = YOLO(args.weights).export(
                format="engine", imgsz=args.imgsz, device=args.device or 0, workspace=2,
                half=prec == "fp16", int8=prec == "int8",
                data=args.data if prec == "int8" else None,  # INT8 calibration uses val images
            )
        m = YOLO(path, task="detect")
        r = dict(format=fmt, file=str(path), size_mb=Path(path).stat().st_size / 1e6 if Path(path).is_file() else None,
                 **bench(m, imgs, args.imgsz, runs=args.runs))
        if not args.no_val:
            v = m.val(data=args.data, split="val", imgsz=args.imgsz, verbose=False, plots=False)
            r.update(mAP50=float(v.box.map50), mAP50_95=float(v.box.map))
        r["meets_100ms"] = r["mean_ms"] < 100
        print(json.dumps(r, indent=2))
        results.append(r)

    out = ROOT / "results" / "optimisation"; out.mkdir(parents=True, exist_ok=True)
    tag = platform.node().replace(" ", "_")
    json.dump(dict(host=tag, machine=platform.machine(), imgsz=args.imgsz, results=results),
              open(out / f"benchmark_{tag}_{args.imgsz}.json", "w"), indent=2)
    print(f"\n{'format':<13}{'ms':>8}{'p95':>8}{'FPS':>8}{'mAP50':>8}")
    for r in results:
        print(f"{r['format']:<13}{r['mean_ms']:>8.1f}{r['p95_ms']:>8.1f}{r['fps']:>8.1f}{r.get('mAP50', float('nan')):>8.3f}")


if __name__ == "__main__":
    main()

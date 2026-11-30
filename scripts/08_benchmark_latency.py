"""STEP 8 - measure latency / FPS of any model file (.pt, .onnx, .engine).

  python scripts/08_benchmark_latency.py --weights best.pt
  python scripts/08_benchmark_latency.py --weights best.engine --anomaly models/anomaly_patchcore.pt

Run it on the Jetson for the numbers that matter. Reports p50 / p95 of END-TO-END time per frame
(pre-process + inference + post-process [+ anomaly + fusion]).  Objective 4: < 100 ms/frame.
"""
import argparse
import json
import time

import cv2
import numpy as np

from droneinspect.fusion import FusionConfig
from droneinspect.hybrid import HybridDetector
from droneinspect.utils import list_images, load_config, resolve


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--anomaly", default=None)
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--device", default="0")
    args = ap.parse_args()

    cfg = load_config()
    dev = "cpu" if args.device == "cpu" else f"cuda:{args.device}"
    det = HybridDetector(args.weights, cfg["classes"], cfg["rare_classes"], args.anomaly,
                         FusionConfig.from_dict(cfg["fusion"]), args.imgsz, dev,
                         cfg["anomaly"]["infer_size"])
    files = list_images(resolve(cfg["paths"]["yolo_dataset"]) / "images" / "test")[: args.n]
    frames = [cv2.imread(str(f)) for f in files] or [np.random.randint(0, 255, (720, 1280, 3), np.uint8)]

    for i in range(args.warmup):                       # warm-up: CUDA init, cudnn autotune, engine load
        det.predict(frames[i % len(frames)])
    rows = [det.predict(frames[i % len(frames)])[2] for i in range(args.n)]

    res = {"weights": args.weights, "anomaly": args.anomaly, "n": args.n}
    for k in ["yolo_ms", "anomaly_ms", "fusion_ms", "total_ms"]:
        v = np.array([r[k] for r in rows])
        res[k] = {"mean": float(v.mean()), "p50": float(np.percentile(v, 50)), "p95": float(np.percentile(v, 95))}
    res["fps_mean"] = 1000.0 / res["total_ms"]["mean"]
    print(json.dumps(res, indent=2))
    print(f"\nObjective 4 (< 100 ms/frame, p95): {'MET' if res['total_ms']['p95'] < 100 else 'NOT MET'}")
    out = resolve(cfg["paths"]["reports"]); out.mkdir(exist_ok=True)
    (out / f"latency_{time.strftime('%Y%m%d_%H%M%S')}.json").write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()

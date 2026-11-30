"""STEP 5 - train + calibrate the anomaly module (Phase 4 / Objective 3).

  python scripts/05_train_anomaly.py --method both

Prototypes PatchCore AND Deep SVDD, reports image-level AUROC (held-out normal tiles vs defect
tiles from the VAL split) and saves both to models/. Pick the better one for the hybrid detector.
Optional: --extra-normal path/to/defect_free_images  (e.g. SDNET2018 'non-cracked' folders)
"""
import argparse
import json

import mlflow
from sklearn.metrics import roc_auc_score

from droneinspect.anomaly.features import FeatureExtractor
from droneinspect.anomaly.models import DeepSVDD, PatchCore
from droneinspect.anomaly.tiles import extract_defect_tiles, extract_normal_tiles
from droneinspect.utils import load_config, resolve, set_seed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", choices=["patchcore", "deepsvdd", "both"], default="both")
    ap.add_argument("--extra-normal", default=None)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    cfg = load_config(); set_seed(cfg["seed"])
    a = cfg["anomaly"]
    out_dir = resolve(cfg["paths"]["models"]); out_dir.mkdir(parents=True, exist_ok=True)

    normals = extract_normal_tiles(cfg, args.extra_normal)
    defects = extract_defect_tiles(cfg, "val")
    print(f"normal tiles: {len(normals)} | defect tiles (val): {len(defects)}")
    assert len(normals) > 50 and len(defects) > 10, "Not enough tiles - check the dataset."

    n_cal = max(10, int(len(normals) * a["calibration_fraction"]))
    fit_tiles, cal_tiles = normals[n_cal:], normals[:n_cal]

    fx = FeatureExtractor(a["backbone"], a["out_dim"], args.device)
    methods = ["patchcore", "deepsvdd"] if args.method == "both" else [args.method]
    mlflow.set_tracking_uri(f"sqlite:///{resolve('mlflow.db')}")
    mlflow.set_experiment("anomaly")
    results = {}
    for m in methods:
        with mlflow.start_run(run_name=m):
            model = PatchCore(fx) if m == "patchcore" else DeepSVDD(fx)
            if m == "patchcore":
                model.fit(fit_tiles, a["coreset_ratio"])
            else:
                model.fit(fit_tiles)
            thr = model.calibrate(cal_tiles, a["calibration_percentile"])
            s_norm, s_def = model.image_scores(cal_tiles), model.image_scores(defects)
            y = [0] * len(s_norm) + [1] * len(s_def)
            auroc = float(roc_auc_score(y, list(s_norm) + list(s_def)))
            fpr = float((s_norm > thr).mean())
            print(f"[{m}] AUROC={auroc:.3f}  threshold={thr:.3f}  normal FPR@thr={fpr:.2%}")
            mlflow.log_params({"method": m, **a})
            mlflow.log_metrics({"auroc": auroc, "threshold": thr, "normal_fpr": fpr})
            model.save(str(out_dir / f"anomaly_{m}.pt"))
            results[m] = {"auroc": auroc, "threshold": thr, "normal_fpr": fpr}

    rep = resolve(cfg["paths"]["reports"]); rep.mkdir(exist_ok=True)
    (rep / "anomaly_comparison.json").write_text(json.dumps(results, indent=2))
    best = max(results, key=lambda k: results[k]["auroc"])
    print(f"\nBest by AUROC: {best}  ->  models/anomaly_{best}.pt")


if __name__ == "__main__":
    main()

"""Phase 4 — fit and compare the two anomaly detectors (PatchCore vs Deep SVDD).

Data you need (SDNET2018 is perfect here — it is image-level 'cracked' / 'uncracked'):
  --normal     defect-free images to learn "normal"      e.g. SDNET2018/D/UD  (+ P/UP, W/UW)
  --anomalous  defective images, ONLY used for scoring    e.g. SDNET2018/D/CD
Also good: crops of background from your inspection images (src/07 has --make-normal-crops).

    python src/06_train_anomaly.py --method patchcore --normal data/raw/SDNET2018/D/UD \
        --anomalous data/raw/SDNET2018/D/CD --max-images 2000 --out models/patchcore.pt
    python src/06_train_anomaly.py --method svdd --normal ... --anomalous ... --out models/svdd.pt

Outputs: model file + results/anomaly/<method>_roc.png, _hist.png, _heatmaps.jpg, _metrics.json
Pick the better one (higher AUROC at acceptable latency) for full integration — that comparison
is a table in your report.
"""
import argparse
import json
import random
import time
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve, f1_score

from anomaly import DeepSVDD, PatchCore
from common import ROOT, list_images, set_seed


def load(paths):
    return [im for im in (cv2.imread(str(p)) for p in paths) if im is not None]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", choices=["patchcore", "svdd"], default="patchcore")
    ap.add_argument("--normal", required=True)
    ap.add_argument("--anomalous", required=True)
    ap.add_argument("--max-images", type=int, default=2000)
    ap.add_argument("--imgsz", type=int, default=224)
    ap.add_argument("--backbone", default=None, help="default wide_resnet50_2 (patchcore) / resnet18 (svdd)")
    ap.add_argument("--coreset", type=float, default=0.01)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--no-pretrained", action="store_true", help="only for offline smoke tests")
    ap.add_argument("--out", default=str(ROOT / "models" / "anomaly.pt"))
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    set_seed(args.seed)

    normal = list_images(args.normal); random.shuffle(normal)
    anom = list_images(args.anomalous); random.shuffle(anom)
    normal = normal[: args.max_images]
    n_fit = int(0.7 * len(normal))
    fit_imgs, val_norm = load(normal[:n_fit]), load(normal[n_fit:])
    val_anom = load(anom[: len(val_norm)])  # balanced evaluation set
    print(f"fit normal {len(fit_imgs)} | eval normal {len(val_norm)} | eval anomalous {len(val_anom)}")

    pre = not args.no_pretrained
    if args.method == "patchcore":
        model = PatchCore(args.backbone or "wide_resnet50_2", args.imgsz, args.coreset, pre)
        model.fit(fit_imgs)
    else:
        model = DeepSVDD(args.backbone or "resnet18", args.imgsz, pre)
        model.fit(fit_imgs, epochs=args.epochs)

    t0 = time.perf_counter()
    s_norm, _ = model.score(val_norm)
    s_anom, maps = model.score(val_anom)
    ms = 1000 * (time.perf_counter() - t0) / (len(val_norm) + len(val_anom))

    y = np.r_[np.zeros(len(s_norm)), np.ones(len(s_anom))]
    s = np.r_[s_norm, s_anom]
    auroc = roc_auc_score(y, s)
    fpr, tpr, thr = roc_curve(y, s)
    # operating threshold: 95th percentile of normal scores => ~5% false-alarm rate.
    model.threshold = float(np.percentile(s_norm, 95))
    pred = (s >= model.threshold).astype(int)
    recall = pred[y == 1].mean(); far = pred[y == 0].mean()
    res = dict(method=args.method, auroc=float(auroc), threshold=model.threshold, recall_at_thr=float(recall),
               false_alarm_rate=float(far), f1_at_thr=float(f1_score(y, pred)), ms_per_image=ms,
               device=model.device)
    print(json.dumps(res, indent=2))

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    model.save(args.out)
    out = ROOT / "results" / "anomaly"; out.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(out / f"{args.method}_metrics.json", "w"), indent=2)

    plt.figure(figsize=(4.5, 4.5)); plt.plot(fpr, tpr, label=f"AUROC={auroc:.3f}"); plt.plot([0, 1], [0, 1], "k--", lw=0.8)
    plt.xlabel("false positive rate"); plt.ylabel("true positive rate"); plt.title(args.method); plt.legend()
    plt.tight_layout(); plt.savefig(out / f"{args.method}_roc.png", dpi=200); plt.close()
    plt.figure(figsize=(6, 4)); plt.hist(s_norm, 40, alpha=0.6, label="normal"); plt.hist(s_anom, 40, alpha=0.6, label="defect")
    plt.axvline(model.threshold, color="k", ls="--", label="threshold"); plt.legend(); plt.xlabel("anomaly score")
    plt.tight_layout(); plt.savefig(out / f"{args.method}_hist.png", dpi=200); plt.close()

    if maps is not None:  # heat-map overlays for the report / viva slides
        tiles = []
        for im, m in list(zip(val_anom, maps))[:8]:
            im = cv2.resize(im, (args.imgsz, args.imgsz))
            hm = cv2.applyColorMap(np.uint8(255 * (m - m.min()) / (np.ptp(m) + 1e-9)), cv2.COLORMAP_JET)
            tiles.append(cv2.vconcat([im, cv2.addWeighted(im, 0.5, hm, 0.5, 0)]))
        cv2.imwrite(str(out / f"{args.method}_heatmaps.jpg"), cv2.hconcat(tiles))
    print(f"Saved model -> {args.out}; figures -> {out}")


if __name__ == "__main__":
    main()

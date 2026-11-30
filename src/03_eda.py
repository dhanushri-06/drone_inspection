"""Phase 2 — exploratory data analysis. Every figure here goes in your report's Data chapter.

    python src/03_eda.py --data data/merged/data.yaml

Writes to results/eda/:
  class_distribution.png   boxes per class per split  (shows the imbalance -> justifies Phase 4)
  box_sizes.png            relative box width vs height (shows how many objects are tiny)
  boxes_per_image.png
  sample_grid.jpg          16 random training images with their boxes drawn (sanity check!)
  summary.csv              numbers for the tables in your report
"""
import argparse
import random
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import yaml

from common import ROOT, label_path_for, list_images, read_yolo_labels


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "data" / "merged" / "data.yaml"))
    ap.add_argument("--out", default=str(ROOT / "results" / "eda"))
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    d = yaml.safe_load(open(args.data))
    names = d["names"]
    base = Path(d["path"])
    rows, per_img = [], []
    for split in ["train", "val", "test"]:
        for img in list_images(base / d[split]):
            labels = read_yolo_labels(label_path_for(img))
            per_img.append(dict(split=split, n=len(labels)))
            for c, x, y, w, h in labels:
                rows.append(dict(split=split, cls=names[c], w=w, h=h, area=w * h))
    df, dfi = pd.DataFrame(rows), pd.DataFrame(per_img)

    plt.figure(figsize=(9, 4))
    sns.countplot(data=df, x="cls", hue="split", order=df["cls"].value_counts().index)
    plt.xticks(rotation=30, ha="right"); plt.ylabel("number of boxes"); plt.xlabel("")
    plt.title("Class distribution per split"); plt.tight_layout(); plt.savefig(out / "class_distribution.png", dpi=200); plt.close()

    plt.figure(figsize=(5, 5))
    sns.scatterplot(data=df.sample(min(len(df), 5000), random_state=0), x="w", y="h", hue="cls", s=6, alpha=0.5)
    plt.xlabel("box width (fraction of image)"); plt.ylabel("box height (fraction of image)")
    plt.title("Box sizes"); plt.tight_layout(); plt.savefig(out / "box_sizes.png", dpi=200); plt.close()

    plt.figure(figsize=(6, 4))
    sns.histplot(data=dfi, x="n", hue="split", discrete=True, multiple="dodge", shrink=0.8)
    plt.xlabel("boxes per image"); plt.tight_layout(); plt.savefig(out / "boxes_per_image.png", dpi=200); plt.close()

    # sample grid with boxes drawn — catches broken conversions instantly
    imgs = list_images(base / d["train"])
    random.seed(0)
    tiles = []
    for p in random.sample(imgs, min(16, len(imgs))):
        im = cv2.imread(str(p)); H, W = im.shape[:2]
        for c, x, y, w, h in read_yolo_labels(label_path_for(p)):
            x1, y1, x2, y2 = int((x - w / 2) * W), int((y - h / 2) * H), int((x + w / 2) * W), int((y + h / 2) * H)
            cv2.rectangle(im, (x1, y1), (x2, y2), (0, 0, 255), max(2, W // 300))
            cv2.putText(im, names[c], (x1, max(15, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, max(0.5, W / 1200), (0, 0, 255), 2)
        tiles.append(cv2.resize(im, (320, 320)))
    while len(tiles) % 4:
        tiles.append(tiles[0] * 0)
    grid = cv2.vconcat([cv2.hconcat(tiles[i:i + 4]) for i in range(0, len(tiles), 4)])
    cv2.imwrite(str(out / "sample_grid.jpg"), grid)

    summary = df.groupby("cls").agg(boxes=("cls", "size"), median_area=("area", "median"),
                                    small_pct=("area", lambda a: 100 * (a < 0.01).mean())).sort_values("boxes")
    summary["share_pct"] = 100 * summary["boxes"] / summary["boxes"].sum()
    summary.to_csv(out / "summary.csv")
    print(summary.round(3))
    print(f"\nImages: {len(dfi)} | background images: {(dfi.n == 0).sum()} | figures in {out}")
    print("Rarest classes (put their IDs in configs/classes.yaml -> rare_classes):",
          list(summary.index[:3]))


if __name__ == "__main__":
    main()

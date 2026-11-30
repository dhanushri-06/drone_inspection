"""Phase 2/4 — synthetic images for RARE defect classes (cut-and-paste with seamless blending).

Why: the proposal planned AirSim synthetic data. Microsoft has archived AirSim (successors:
Colosseum, Project AirSim) and setting up Unreal Engine can eat weeks. This script is a
lightweight, reproducible alternative you can run today; you can still add simulator
frames as background images (--backgrounds) for a sim-to-real flavour.

How: take real rare-class defect crops from the TRAIN split, randomly scale/rotate/flip
them, and blend them (cv2.seamlessClone) into defect-free background images. Labels are
written automatically.

RULE: synthetic images go into TRAIN ONLY. Never into val/test — you must evaluate on real data.

    python src/10_synthetic_rare.py --backgrounds data/raw/SDNET2018/W/UW --n 2000
Then retrain with 04 and compare (with vs without synthetic) -> an ablation table for the report.
"""
import argparse
import random
from pathlib import Path

import cv2
import numpy as np
import yaml
from tqdm import tqdm

from common import ROOT, label_path_for, list_images, load_classes, read_yolo_labels, set_seed, write_yolo_labels


def collect_crops(train_dir, rare, max_per_class=500):
    crops = {c: [] for c in rare}
    for p in list_images(train_dir):
        rows = [r for r in read_yolo_labels(label_path_for(p)) if r[0] in rare]
        if not rows:
            continue
        im = cv2.imread(str(p)); H, W = im.shape[:2]
        for c, x, y, w, h in rows:
            x1, y1, x2, y2 = int((x - w / 2) * W), int((y - h / 2) * H), int((x + w / 2) * W), int((y + h / 2) * H)
            crop = im[max(0, y1):y2, max(0, x1):x2]
            if crop.shape[0] > 16 and crop.shape[1] > 16 and len(crops[c]) < max_per_class:
                crops[c].append(crop)
    return crops


def paste(bg, crop):
    H, W = bg.shape[:2]
    s = random.uniform(0.6, 1.4)
    crop = cv2.resize(crop, None, fx=s, fy=s)
    if random.random() < 0.5: crop = cv2.flip(crop, 1)
    if random.random() < 0.5: crop = cv2.rotate(crop, random.choice([cv2.ROTATE_90_CLOCKWISE, cv2.ROTATE_180]))
    h, w = crop.shape[:2]
    if h >= H - 4 or w >= W - 4:
        f = 0.5 * min(H / h, W / w); crop = cv2.resize(crop, None, fx=f, fy=f); h, w = crop.shape[:2]
    cx, cy = random.randint(w // 2 + 2, W - w // 2 - 2), random.randint(h // 2 + 2, H - h // 2 - 2)
    mask = np.full(crop.shape[:2], 255, np.uint8)
    out = cv2.seamlessClone(crop, bg, mask, (cx, cy), cv2.NORMAL_CLONE)
    return out, ((cx) / W, (cy) / H, w / W, h / H)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backgrounds", required=True, help="defect-free images (SDNET 'U' folders, sim frames, ...)")
    ap.add_argument("--data", default=str(ROOT / "data" / "merged" / "data.yaml"))
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--max-paste", type=int, default=3)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    set_seed(args.seed)

    d = yaml.safe_load(open(args.data))
    train = Path(d["path"]) / d["train"]
    rare = load_classes()["rare_classes"]
    crops = {c: v for c, v in collect_crops(train, rare).items() if v}
    if not crops:
        raise SystemExit("No rare-class crops found in train split — check rare_classes in configs/classes.yaml")
    print({d["names"][c]: len(v) for c, v in crops.items()}, "source crops")
    bgs = list_images(args.backgrounds)

    for i in tqdm(range(args.n), desc="synthetic"):
        bg = cv2.imread(str(random.choice(bgs)))
        if bg is None or min(bg.shape[:2]) < 64:
            continue
        if max(bg.shape[:2]) < 640:
            bg = cv2.resize(bg, None, fx=640 / max(bg.shape[:2]), fy=640 / max(bg.shape[:2]))
        rows = []
        for _ in range(random.randint(1, args.max_paste)):
            c = random.choice(list(crops))
            try:
                bg, box = paste(bg, random.choice(crops[c]))
                rows.append((c, *box))
            except cv2.error:
                pass
        if rows:
            name = f"synthetic__{i:05d}"
            cv2.imwrite(str(train / f"{name}.jpg"), bg)
            write_yolo_labels(label_path_for(train / f"{name}.jpg"), rows)
    print(f"Added synthetic images to {train}. Delete files starting 'synthetic__' to undo.")


if __name__ == "__main__":
    main()

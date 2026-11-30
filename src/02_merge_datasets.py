"""Phase 2 — merge every YOLO-format source into ONE dataset with a 70:15:15 split.

What it does
  1. Reads each source folder (CODEBRIM output from step 01, Roboflow exports in
     "YOLOv8" format, AirSim captures, ...).
  2. Re-maps each source's class names onto the unified list in configs/classes.yaml.
  3. Groups near-duplicate images so they never land in different splits
     (Roboflow exports contain 'img_jpg.rf.<hash>.jpg' augmented copies of the same
     photo — putting copies in train AND test is data leakage and inflates mAP).
  4. Does a stratified 70/15/15 split (stratified on each image's rarest class) with a
     fixed seed, and writes data/merged/{train,val,test}/{images,labels} + data.yaml.
  5. Writes data/merged/manifest.csv (image, source, split) — put this in your appendix.

Usage:
    python src/02_merge_datasets.py \
        --source codebrim=data/sources/codebrim \
        --source roboflow_insulator=data/raw/insulator-yolov8 \
        --source roboflow_rust=data/raw/rust-yolov8 \
        --source airsim=data/sources/airsim \
        --negatives data/raw/SDNET2018/D/UD  --max-negatives 1500 \
        --out data/merged
"""
from __future__ import annotations

import argparse
import re
import shutil
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd
import yaml
from sklearn.model_selection import train_test_split

from common import ROOT, label_path_for, list_images, load_classes, read_yolo_labels, set_seed, write_yolo_labels

RF_SUFFIX = re.compile(r"(_(jpg|jpeg|png))?\.rf\.[0-9a-f]+$", re.I)


def source_names(folder: Path) -> list[str]:
    """Class names of a source: names.txt (from step 01) or data.yaml (Roboflow)."""
    if (folder / "names.txt").exists():
        return [l.strip().lower() for l in (folder / "names.txt").read_text().splitlines() if l.strip()]
    for y in folder.rglob("data.yaml"):
        names = yaml.safe_load(open(y))["names"]
        if isinstance(names, dict):
            names = [names[k] for k in sorted(names)]
        return [str(n).strip().lower() for n in names]
    raise FileNotFoundError(f"No names.txt or data.yaml in {folder}")


def group_key(src: str, img: Path) -> str:
    return f"{src}/{RF_SUFFIX.sub('', img.stem)}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", action="append", required=True, help="name=path (name must exist in source_maps)")
    ap.add_argument("--negatives", help="folder of defect-free images (e.g. SDNET2018 'U' folders)")
    ap.add_argument("--max-negatives", type=int, default=1000)
    ap.add_argument("--out", default=str(ROOT / "data" / "merged"))
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    set_seed(args.seed)

    cfg = load_classes()
    uni = cfg["name_to_id"]
    records, dropped, box_counts = [], Counter(), Counter()

    for spec in args.source:
        src, path = spec.split("=", 1)
        folder = Path(path)
        names = source_names(folder)
        cmap = cfg["source_maps"].get(src)
        if cmap is None:
            raise KeyError(f"Add a '{src}' entry under source_maps in configs/classes.yaml")
        for img in list_images(folder):
            rows = []
            for c, x, y, w, h in read_yolo_labels(label_path_for(img)):
                src_name = names[c] if c < len(names) else str(c)
                tgt = cmap.get(src_name)
                if tgt is None:
                    dropped[f"{src}:{src_name}"] += 1
                    continue
                rows.append((uni[tgt], x, y, w, h))
                box_counts[tgt] += 1
            if rows:
                records.append(dict(img=img, src=src, rows=rows, group=group_key(src, img)))

    if args.negatives:
        negs = list_images(args.negatives)[: args.max_negatives]
        records += [dict(img=p, src="negative", rows=[], group=f"neg/{p.stem}") for p in negs]
        print(f"Added {len(negs)} background (defect-free) images")

    # stratify on the rarest class in each group, so rare defects appear in every split
    freq = Counter(r[0] for rec in records for r in rec["rows"])
    groups = defaultdict(list)
    for rec in records:
        groups[rec["group"]].append(rec)
    gkeys = list(groups)

    def strat_label(k):
        cls = [r[0] for rec in groups[k] for r in rec["rows"]]
        return min(cls, key=lambda c: freq[c]) if cls else -1

    strat = [strat_label(k) for k in gkeys]
    # classes with < 3 groups cannot be stratified — fold them into one bucket
    sc = Counter(strat)
    strat = [s if sc[s] >= 3 else -2 for s in strat]
    try:
        g_train, g_tmp, _, s_tmp = train_test_split(gkeys, strat, test_size=0.30, stratify=strat, random_state=args.seed)
        g_val, g_test = train_test_split(g_tmp, test_size=0.50, stratify=s_tmp, random_state=args.seed)
    except ValueError:  # tiny datasets: fall back to random split
        g_train, g_tmp = train_test_split(gkeys, test_size=0.30, random_state=args.seed)
        g_val, g_test = train_test_split(g_tmp, test_size=0.50, random_state=args.seed)

    out = Path(args.out)
    if out.exists():
        shutil.rmtree(out)
    manifest = []
    for split, keys in [("train", g_train), ("val", g_val), ("test", g_test)]:
        for k in keys:
            for rec in groups[k]:
                new_name = f"{rec['src']}__{rec['img'].name}"
                dst = out / split / "images" / new_name
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(rec["img"], dst)
                write_yolo_labels(out / split / "labels" / (Path(new_name).stem + ".txt"), rec["rows"])
                manifest.append(dict(image=new_name, source=rec["src"], split=split, n_boxes=len(rec["rows"])))

    yaml.safe_dump(
        dict(path=str(out.resolve()), train="train/images", val="val/images", test="test/images",
             names={int(k): v for k, v in cfg["names"].items()}),
        open(out / "data.yaml", "w"), sort_keys=False)
    df = pd.DataFrame(manifest)
    df.to_csv(out / "manifest.csv", index=False)

    print("\nImages per split:\n", df.groupby(["split", "source"]).size().unstack(fill_value=0))
    print("\nBoxes per unified class:")
    for n, c in box_counts.most_common():
        print(f"  {n:<18} {c}")
    if dropped:
        print("\nDropped (not in source_maps) — check these are intentional:")
        for k, v in dropped.most_common():
            print(f"  {k:<30} {v}")
    print(f"\nTotal images: {len(df)}  (Objective 1 target: >= 10,000)")


if __name__ == "__main__":
    main()

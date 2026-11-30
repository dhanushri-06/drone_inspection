"""STEP 2 - build one unified YOLO dataset from all sources (Phase 2 / Objective 1).

  python scripts/02_prepare_dataset.py

Does: read each source -> map classes -> drop duplicates (md5) -> stratified 70/15/15 split
-> write data/yolo/{images,labels}/{train,val,test} + dataset.yaml + split_manifest.csv
"""
import csv
import shutil
import sys
from pathlib import Path

import cv2
from tqdm import tqdm

from droneinspect.data.convert import read_coco, read_voc, read_yolo
from droneinspect.data.split import stratified_split, stratum_keys
from droneinspect.utils import file_md5, list_images, load_config, resolve, set_seed


def collect(cfg: dict) -> list[dict]:
    classes = cfg["classes"]
    cid = {c: i for i, c in enumerate(classes)}
    items, seen = [], set()
    for src, sc in cfg["sources"].items():
        root = resolve(sc["path"])
        if not root.exists():
            print(f"[skip] {src}: {root} not found")
            continue
        cmap = sc.get("class_map", {})
        fmt = sc["format"]
        coco = read_coco(root / "annotations.json") if fmt == "coco" else None
        imgs = list_images(root / "images")
        n_before = len(items)
        for img in tqdm(imgs, desc=src):
            h = file_md5(img)
            if h in seen:                       # exact duplicate -> would leak across splits
                continue
            seen.add(h)
            if fmt == "yolo":
                raw = read_yolo(root / "labels" / f"{img.stem}.txt", sc["names"])
            elif fmt == "voc":
                raw = read_voc(root / "annotations" / f"{img.stem}.xml", list(cmap))
            else:
                raw = coco.get(img.name, [])
            boxes = []
            for name, xc, yc, w, hh in raw:
                tgt = cmap.get(name)
                if tgt in cid and w > 0.002 and hh > 0.002:
                    boxes.append((cid[tgt], xc, yc, w, hh))
            items.append({"src": src, "path": img, "boxes": boxes})
        print(f"  {src}: {len(items) - n_before} unique images")
    return items


def main():
    cfg = load_config()
    set_seed(cfg["seed"])
    items = collect(cfg)
    if not items:
        sys.exit("No images found. Put datasets under data/raw/<source>/ (see configs/project.yaml).")

    # Cap background-only images (kept as hard negatives).
    defect = [i for i in items if i["boxes"]]
    bg = [i for i in items if not i["boxes"]]
    cap = int(cfg["split"]["max_background_fraction"] * len(defect) / max(1e-9, 1 - cfg["split"]["max_background_fraction"]))
    items = defect + bg[:cap]
    print(f"Defect images: {len(defect)}, background kept: {min(len(bg), cap)}")

    keys = stratum_keys([{b[0] for b in i["boxes"]} for i in items])
    tr, va, te = stratified_split(
        keys, tuple(cfg["split"]["ratios"]), cfg["split"]["min_group_size"], cfg["seed"]
    )
    out = resolve(cfg["paths"]["yolo_dataset"])
    if out.exists():
        shutil.rmtree(out)
    manifest = []
    for split, idxs in [("train", tr), ("val", va), ("test", te)]:
        (out / "images" / split).mkdir(parents=True)
        (out / "labels" / split).mkdir(parents=True)
        for i in tqdm(idxs, desc=f"write {split}"):
            it = items[i]
            stem = f"{it['src']}_{it['path'].stem}"
            dst = out / "images" / split / f"{stem}{it['path'].suffix.lower()}"
            if cfg["split"]["copy_mode"] == "symlink":
                dst.symlink_to(it["path"].resolve())
            else:
                shutil.copy2(it["path"], dst)
            lines = [f"{c} {xc:.6f} {yc:.6f} {w:.6f} {h:.6f}" for c, xc, yc, w, h in it["boxes"]]
            (out / "labels" / split / f"{stem}.txt").write_text("\n".join(lines))
            manifest.append((split, it["src"], dst.name, len(it["boxes"])))

    names = "\n".join(f"  {i}: {c}" for i, c in enumerate(cfg["classes"]))
    (out / "dataset.yaml").write_text(
        f"path: {out.resolve()}\ntrain: images/train\nval: images/val\ntest: images/test\nnames:\n{names}\n"
    )
    with open(out / "split_manifest.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["split", "source", "image", "n_boxes"])
        w.writerows(manifest)
    print(f"\nDone. {len(items)} images -> {out}")
    print("Objective 1 target: >= 10,000 annotated images, >= 5 classes.")


if __name__ == "__main__":
    main()

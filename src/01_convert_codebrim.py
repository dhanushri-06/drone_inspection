"""Phase 2 — convert CODEBRIM (Pascal-VOC style XML) to YOLO format.

CODEBRIM's original images come with one XML file per image. Each <object> has a
<bndbox> and a <Defect> block of 0/1 flags (Crack, Spallation, Efflorescence,
ExposedBars, CorrosionStain). One box can carry several defects, so we write one
YOLO row per (box, defect) pair.

The script also accepts ordinary VOC XML where the class is in <name>, so you can
reuse it for any other VOC-format dataset.

Usage:
    python src/01_convert_codebrim.py \
        --images  data/raw/CODEBRIM/original_dataset/images \
        --xml     data/raw/CODEBRIM/original_dataset/annotations \
        --out     data/sources/codebrim
Output: data/sources/codebrim/images/*.jpg + labels/*.txt + names.txt
"""
from __future__ import annotations

import argparse
import shutil
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

from tqdm import tqdm

from common import list_images, write_yolo_labels

DEFECT_TAGS = ["Crack", "Spallation", "Efflorescence", "ExposedBars", "CorrosionStain"]


def parse_xml(xml_path: Path):
    root = ET.parse(xml_path).getroot()
    size = root.find("size")
    W, H = float(size.find("width").text), float(size.find("height").text)
    boxes = []
    for obj in root.iter("object"):
        bb = obj.find("bndbox")
        x1, y1, x2, y2 = (float(bb.find(k).text) for k in ("xmin", "ymin", "xmax", "ymax"))
        defect = obj.find("Defect")
        if defect is not None:  # CODEBRIM multi-label format
            names = [t.lower() for t in DEFECT_TAGS if defect.find(t) is not None and defect.find(t).text.strip() == "1"]
        else:  # plain VOC
            names = [obj.find("name").text.strip().lower()]
        for n in names:
            boxes.append((n, x1, y1, x2, y2))
    return W, H, boxes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", required=True)
    ap.add_argument("--xml", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    out = Path(args.out)
    (out / "images").mkdir(parents=True, exist_ok=True)
    names: list[str] = []
    counts, missing = Counter(), 0

    for img in tqdm(list_images(args.images), desc="CODEBRIM"):
        xml = Path(args.xml) / (img.stem + ".xml")
        if not xml.exists():
            missing += 1
            continue
        W, H, boxes = parse_xml(xml)
        rows = []
        for n, x1, y1, x2, y2 in boxes:
            if n not in names:
                names.append(n)
            # clip, then convert corner coords -> normalised centre/width/height
            x1, x2 = max(0, x1), min(W, x2)
            y1, y2 = max(0, y1), min(H, y2)
            if x2 <= x1 or y2 <= y1:
                continue
            rows.append((names.index(n), (x1 + x2) / 2 / W, (y1 + y2) / 2 / H, (x2 - x1) / W, (y2 - y1) / H))
            counts[n] += 1
        shutil.copy2(img, out / "images" / img.name)
        write_yolo_labels(out / "labels" / (img.stem + ".txt"), rows)

    (out / "names.txt").write_text("\n".join(names) + "\n")
    print(f"\nWrote {out}. Images without XML skipped: {missing}")
    for n, c in counts.most_common():
        print(f"  {n:<16} {c} boxes")


if __name__ == "__main__":
    main()

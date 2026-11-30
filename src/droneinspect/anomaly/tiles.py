"""Build the data the anomaly module needs from the YOLO dataset (train split only -> no leakage).

* normal tiles: 256x256 crops that do NOT overlap any labelled defect box
* defect tiles: 256x256 crops centred on labelled defects (used only to measure AUROC)
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from droneinspect.utils import list_images, resolve


def _read_boxes(label_path: Path) -> list[tuple[int, float, float, float, float]]:
    if not label_path.exists():
        return []
    rows = [l.split() for l in label_path.read_text().splitlines() if l.strip()]
    return [(int(r[0]), *map(float, r[1:5])) for r in rows]


def _resize_long_side(im: np.ndarray, size: int) -> np.ndarray:
    h, w = im.shape[:2]
    s = size / max(h, w)
    return cv2.resize(im, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)


def extract_normal_tiles(cfg: dict, extra_dir: str | None = None, per_image: int = 4,
                         margin: int = 16) -> list[np.ndarray]:
    a = cfg["anomaly"]
    T, size, cap = a["tile_size"], a["infer_size"], a["max_train_tiles"]
    root = resolve(cfg["paths"]["yolo_dataset"])
    rng = np.random.default_rng(cfg["seed"])
    sources = [(p, root / "labels" / "train" / f"{p.stem}.txt") for p in list_images(root / "images" / "train")]
    if extra_dir:                                              # external defect-free images (e.g. SDNET 'non-cracked')
        sources += [(p, None) for p in list_images(extra_dir)]
    rng.shuffle(sources)

    tiles: list[np.ndarray] = []
    for img_path, lab in sources:
        im = cv2.imread(str(img_path))
        if im is None:
            continue
        im = _resize_long_side(im, size)
        H, W = im.shape[:2]
        boxes = _read_boxes(lab) if lab is not None else []
        px = [((xc - w / 2) * W - margin, (yc - h / 2) * H - margin,
               (xc + w / 2) * W + margin, (yc + h / 2) * H + margin) for _, xc, yc, w, h in boxes]
        cands = []
        for y in range(0, H - T + 1, T):
            for x in range(0, W - T + 1, T):
                clash = any(x < bx2 and x + T > bx1 and y < by2 and y + T > by1 for bx1, by1, bx2, by2 in px)
                if not clash:
                    cands.append((x, y))
        if cands:
            for k in rng.choice(len(cands), size=min(per_image, len(cands)), replace=False):
                x, y = cands[k]
                tiles.append(im[y:y + T, x:x + T].copy())
        if len(tiles) >= cap:
            break
    return tiles[:cap]


def extract_defect_tiles(cfg: dict, split: str = "val", max_tiles: int = 300) -> list[np.ndarray]:
    a = cfg["anomaly"]
    T, size = a["tile_size"], a["infer_size"]
    root = resolve(cfg["paths"]["yolo_dataset"])
    tiles: list[np.ndarray] = []
    for p in list_images(root / "images" / split):
        boxes = _read_boxes(root / "labels" / split / f"{p.stem}.txt")
        if not boxes:
            continue
        im = cv2.imread(str(p))
        if im is None:
            continue
        im = _resize_long_side(im, size)
        H, W = im.shape[:2]
        if H < T or W < T:
            continue
        _, xc, yc, *_ = boxes[0]
        x = int(np.clip(xc * W - T / 2, 0, W - T))
        y = int(np.clip(yc * H - T / 2, 0, H - T))
        tiles.append(im[y:y + T, x:x + T].copy())
        if len(tiles) >= max_tiles:
            break
    return tiles

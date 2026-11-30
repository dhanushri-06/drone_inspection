"""Shared helpers used by every script in src/."""
from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def load_classes(path: Path | str = ROOT / "configs" / "classes.yaml") -> dict:
    with open(path) as f:
        cfg = yaml.safe_load(f)
    cfg["name_to_id"] = {v: int(k) for k, v in cfg["names"].items()}
    return cfg


def set_seed(seed: int = 42) -> None:
    """Fix every random source so results in the report are reproducible."""
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def list_images(folder: Path | str) -> list[Path]:
    folder = Path(folder)
    return sorted(p for p in folder.rglob("*") if p.suffix.lower() in IMG_EXTS)


def label_path_for(img_path: Path) -> Path:
    """YOLO convention: .../images/x.jpg  ->  .../labels/x.txt"""
    parts = list(img_path.parts)
    for i in range(len(parts) - 1, -1, -1):
        if parts[i] == "images":
            parts[i] = "labels"
            break
    return Path(*parts).with_suffix(".txt")


def read_yolo_labels(txt: Path) -> list[tuple[int, float, float, float, float]]:
    if not txt.exists():
        return []
    rows = []
    for line in txt.read_text().strip().splitlines():
        p = line.split()
        if len(p) >= 5:
            rows.append((int(p[0]), *map(float, p[1:5])))
    return rows


def write_yolo_labels(txt: Path, rows) -> None:
    txt.parent.mkdir(parents=True, exist_ok=True)
    txt.write_text("".join(f"{c} {x:.6f} {y:.6f} {w:.6f} {h:.6f}\n" for c, x, y, w, h in rows))

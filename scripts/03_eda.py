"""STEP 3 - exploratory data analysis (Phase 2). Run:  python scripts/03_eda.py
Outputs class-distribution tables/plots to reports/eda/ so you can justify augmentation choices."""
from collections import Counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from droneinspect.utils import load_config, resolve


def main():
    cfg = load_config()
    root = resolve(cfg["paths"]["yolo_dataset"])
    names = cfg["classes"]
    out = resolve(cfg["paths"]["reports"]) / "eda"
    out.mkdir(parents=True, exist_ok=True)

    inst, imgs, sizes = {}, {}, []
    for split in ["train", "val", "test"]:
        ic, mc = Counter(), Counter()
        for lf in (root / "labels" / split).glob("*.txt"):
            rows = [l.split() for l in lf.read_text().splitlines() if l.strip()]
            for r in rows:
                ic[names[int(r[0])]] += 1
                sizes.append((names[int(r[0])], float(r[3]) * float(r[4])))
            for c in {names[int(r[0])] for r in rows}:
                mc[c] += 1
        inst[split], imgs[split] = ic, mc

    df_inst = pd.DataFrame(inst).reindex(names).fillna(0).astype(int)
    df_imgs = pd.DataFrame(imgs).reindex(names).fillna(0).astype(int)
    df_inst.to_csv(out / "instances_per_class.csv")
    df_imgs.to_csv(out / "images_per_class.csv")
    print("Instances per class:\n", df_inst, "\n")
    tot = df_inst.sum(axis=1)
    print(f"Imbalance ratio (max/min): {tot.max() / max(1, tot.min()):.1f}")
    print("Classes below 5% of instances (candidates for rare_classes in the config):",
          [c for c, v in tot.items() if v / tot.sum() < 0.05])

    ax = df_inst.plot(kind="bar", figsize=(8, 4), title="Instances per class")
    ax.set_ylabel("count"); plt.tight_layout(); plt.savefig(out / "class_distribution.png", dpi=150)

    sz = pd.DataFrame(sizes, columns=["cls", "area"])
    ax = sz.boxplot(column="area", by="cls", figsize=(8, 4), rot=30)
    ax.set_yscale("log"); ax.set_ylabel("box area / image area (log)")
    plt.suptitle(""); plt.title("Box size by class (small = hard)"); plt.tight_layout()
    plt.savefig(out / "box_sizes.png", dpi=150)
    print(f"Saved plots + CSVs to {out}")


if __name__ == "__main__":
    main()

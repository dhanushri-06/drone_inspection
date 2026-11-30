import numpy as np

from droneinspect.data.split import stratified_split, stratum_keys
from droneinspect.fusion import Detection, FusionConfig, box_anomaly, fuse
from droneinspect.metrics import DetectionCounter, iou_xyxy


def test_split_sizes_and_no_overlap():
    rng = np.random.default_rng(0)
    classes = [set(rng.choice(5, size=rng.integers(0, 3), replace=False).tolist()) for _ in range(1000)]
    keys = stratum_keys(classes)
    tr, va, te = stratified_split(keys, (0.7, 0.15, 0.15), 10, 42)
    assert len(set(tr) & set(va)) == len(set(tr) & set(te)) == len(set(va) & set(te)) == 0
    assert len(tr) + len(va) + len(te) == 1000
    assert abs(len(tr) / 1000 - 0.70) < 0.02 and abs(len(va) / 1000 - 0.15) < 0.02


def test_split_is_reproducible():
    keys = ["a"] * 100 + ["b"] * 50 + ["c"] * 3
    s1 = stratified_split(keys, seed=1)
    s2 = stratified_split(keys, seed=1)
    assert all((x == y).all() for x, y in zip(s1, s2))


def test_iou():
    assert iou_xyxy((0, 0, 10, 10), (0, 0, 10, 10)) == 1.0
    assert iou_xyxy((0, 0, 10, 10), (20, 20, 30, 30)) == 0.0


def test_counter_recall_and_fp():
    c = DetectionCounter(2)
    c.update([(0, 0.9, 0, 0, 10, 10), (1, 0.8, 50, 50, 60, 60)],
             [(0, 0, 0, 10, 10), (1, 100, 100, 110, 110)])
    pc = c.per_class(["a", "b"])
    assert pc["a"]["recall"] == 1.0
    assert pc["b"]["recall"] == 0.0 and pc["b"]["fp"] == 1 and pc["b"]["fn"] == 1


def _amap_with_blob(box, val=0.9, shape=(200, 200)):
    m = np.zeros(shape, dtype=np.float32)
    x1, y1, x2, y2 = box
    m[y1:y2, x1:x2] = val
    return m


def test_rare_class_recovered_only_with_anomaly_support():
    cfg = FusionConfig()
    box = (40, 40, 100, 100)
    raw = [Detection(3, "exposed_rebar", 0.15, box)]
    with_anom = fuse(raw, _amap_with_blob(box), cfg, rare_ids={3}, with_novel=False)
    no_anom = fuse(raw, np.zeros((200, 200), np.float32), cfg, rare_ids={3}, with_novel=False)
    baseline = fuse(raw, None, cfg, rare_ids={3})
    assert len(with_anom) == 1 and with_anom[0].source == "yolo+anomaly"
    assert no_anom == [] and baseline == []


def test_common_class_low_conf_is_dropped_even_if_anomalous():
    cfg = FusionConfig()
    box = (40, 40, 100, 100)
    raw = [Detection(0, "crack", 0.15, box)]
    assert fuse(raw, _amap_with_blob(box), cfg, rare_ids={3}, with_novel=False) == []


def test_novel_region_emitted_and_explained_region_not():
    cfg = FusionConfig()
    amap = _amap_with_blob((120, 120, 180, 180))
    out = fuse([], amap, cfg, rare_ids=set())
    assert len(out) == 1 and out[0].name == "unknown_anomaly" and out[0].needs_review
    explained = [Detection(0, "crack", 0.9, (115, 115, 185, 185))]
    out2 = fuse(explained, amap, cfg, rare_ids=set())
    assert all(d.name != "unknown_anomaly" for d in out2)


def test_disagreement_flag():
    cfg = FusionConfig()
    box = (10, 10, 60, 60)
    out = fuse([Detection(0, "crack", 0.95, box)], np.zeros((100, 100), np.float32), cfg, set(), False)
    assert out[0].needs_review
    assert box_anomaly(np.zeros((100, 100), np.float32), box) == 0.0

# Autonomous Drone Inspection with Deep-Learning Anomaly Detection

Code for the MSc project proposal *"Autonomous Drone Inspection with Deep Learning-Based Anomaly Detection"*.
Each step below matches a phase / objective in your proposal.

```
configs/project.yaml        <- ONE config for everything (classes, paths, thresholds)
src/droneinspect/           <- library code (data conversion, split, anomaly models, fusion, metrics, hybrid detector)
scripts/01..09_*.py         <- the numbered steps you run, in order
ros2_ws/src/drone_inspection<- ROS 2 Humble package (inspection node + AirSim camera bridge)
simulation/airsim_missions.py <- 3 mission profiles (linear, orbit, lawnmower)
tests/                      <- unit tests (split, metrics, fusion) - run with `pytest`
```

## Read this first (things that will affect your plan)

1. **Jetson Nano + INT8 (Objective 4).** To my knowledge the original Jetson Nano (Maxwell GPU) has no useful INT8 acceleration in TensorRT, and YOLOv8-medium is unlikely to reach <100 ms there even in FP16. Please verify against NVIDIA's docs, and consider a fallback: use `yolov8s`/`yolov8n`, or make **Jetson Orin NX** the primary target (your proposal already lists it as secondary). The code supports all of these via the same scripts.
2. **"Jointly trained" hybrid (Section 3.6).** What is implemented here is *late fusion*: YOLO and the anomaly model are trained separately and combined by `fusion.py`. That's a sound, testable design, but it isn't a jointly trained network. Either reword the novelty claim or treat joint training as future work.
3. **AirSim was archived by Microsoft (2023).** It still works, and community forks (e.g. Colosseum) continue it. Gazebo + PX4 SITL is the alternative; only `simulation/airsim_missions.py` and `airsim_camera_bridge.py` are AirSim-specific; the ROS 2 node only needs an image topic.
4. **Defects can't be "injected" from code.** Synthetic labelled data needs 3D assets/textures with defects in Unreal Engine. The missions script can fly and record frames; labelling them (e.g. via segmentation camera or manually) is a separate piece of work.
5. **Possible data leakage.** Near-duplicate images (crops of the same bridge) in different splits inflate scores. Exact duplicates are removed by hash; if your sources contain near-duplicates, group them before splitting.
6. **Tested here:** unit tests (split, metrics, fusion), the data pipeline (steps 2-3) and tile extraction on synthetic data, and waypoint generation. **Not run here** (needs GPU/ROS/AirSim): training, anomaly models, export, ROS node. They are syntax-checked; expect to fix small integration issues on your machine.

---

## Step 1 - Environment (Phase 1, Weeks 1-2)
```bash
python -m venv .venv && source .venv/bin/activate
# install PyTorch for your CUDA version first: https://pytorch.org/get-started/locally/
pip install -r requirements.txt
pip install -e .
python scripts/01_check_env.py          # shows library versions + GPU
pytest -q                               # 8 tests should pass
mlflow ui                               # optional: experiment dashboard at http://127.0.0.1:5000
```

## Step 2 - Build the dataset (Phase 2, Weeks 3-4, Objective 1)
1. Download datasets into `data/raw/<source>/` using this layout (see `configs/project.yaml`):
   - `images/*.jpg` plus `labels/*.txt` (YOLO) **or** `annotations/*.xml` (VOC) **or** `annotations.json` (COCO)
2. Edit `class_map` per source so source class names map to your 5 project classes.
   For CODEBRIM check the exact XML tag names in your download and adjust `class_map` keys.
3. Run:
```bash
python scripts/02_prepare_dataset.py
```
Produces `data/yolo/{images,labels}/{train,val,test}`, `dataset.yaml`, and `split_manifest.csv`
(stratified 70/15/15, duplicates removed). **Goal: >= 10,000 images, >= 5 classes.** If you fall short, add AirSim images (Step 10).

## Step 3 - Exploratory data analysis (Phase 2)
```bash
python scripts/03_eda.py
```
Check `reports/eda/`: instances per class, imbalance ratio, box sizes. Put classes the script flags
(<5% of instances) into `rare_classes` in the config. These are what Step 6 optimises for.

## Step 4 - Baseline YOLOv8-medium (Phase 3, Weeks 5-6, Objective 2)
```bash
python scripts/04_train_baseline.py
```
Logs to MLflow, saves `runs/baseline_yolov8m/weights/best.pt` and `reports/baseline_yolov8m.json`.
**Goal: val mAP@0.5 >= 0.75.** If below: look at `runs/.../confusion_matrix.png` and per-class recall,
train longer / larger `--imgsz` (small cracks), fix label noise, and add synthetic data for weak classes.

## Step 5 - Anomaly module (Phase 4, Weeks 7-9)
```bash
python scripts/05_train_anomaly.py --method both        # PatchCore AND Deep SVDD
# optional extra defect-free images, e.g. SDNET2018 'non-cracked':  --extra-normal /path/to/folder
```
Builds defect-free 256px tiles from the **train** split only (tiles overlapping any defect box are
excluded), fits both models, calibrates a threshold on held-out normal tiles, and reports image-level
AUROC to `reports/anomaly_comparison.json`. Keep the better one.
Tip: `backbone: resnet18` in the config is much faster/lighter for the Jetson.

## Step 6 - Hybrid evaluation (Phase 4, Objective 3)
```bash
python scripts/06_eval_hybrid.py --weights runs/baseline_yolov8m/weights/best.pt \
       --anomaly models/anomaly_patchcore.pt --split val      # tune fusion thresholds here
python scripts/06_eval_hybrid.py ... --split test              # report ONCE, never tune on test
```
How fusion works (`src/droneinspect/fusion.py`): rare classes are accepted at a lower YOLO confidence
if the anomaly map also fires in the box; unexplained anomalous regions become `unknown_anomaly`;
strong disagreement between YOLO and anomaly score flags `needs_review`.
**Goal: >= +5 pp macro-recall on rare classes.** Tune `fusion:` in the config (`rare_conf`, `anomaly_confirm`).

## Step 7 - Export & quantise (Phase 5, Weeks 10-11, Objective 4)
```bash
python scripts/07_export_optimize.py --weights runs/baseline_yolov8m/weights/best.pt --format onnx
# on the Jetson itself (engines are device-specific):
python scripts/07_export_optimize.py --weights best.pt --format engine          # FP16
python scripts/07_export_optimize.py --weights best.pt --format engine --int8   # INT8 (see note 1)
```
Each export is re-validated on the test split so you see exactly how much mAP quantisation cost.
Knowledge distillation is not implemented; the simpler route is training a smaller student
(`--model yolov8s.pt`) and comparing.

## Step 8 - Latency benchmark (Objective 4)
```bash
python scripts/08_benchmark_latency.py --weights best.engine --anomaly models/anomaly_patchcore.pt
```
Reports p50/p95 for YOLO, anomaly, fusion and total per frame. Run it **on the Jetson**.

## Step 9 - ROS 2 integration + simulation (Phase 6, Weeks 12-13, Objective 5)
```bash
# ROS 2 Humble (Ubuntu 22.04). Use the SAME python env where you ran `pip install -e .`
cd ros2_ws && colcon build --packages-select drone_inspection && source install/setup.bash

# terminal 1 - AirSim running, then:
ros2 run drone_inspection airsim_camera_bridge
# terminal 2 - the detector node:
ros2 run drone_inspection inspection_node --ros-args \
   -p weights:=/abs/path/best.pt -p anomaly_model:=/abs/path/anomaly_patchcore.pt
# terminal 3 - fly a mission:
python simulation/airsim_missions.py linear
python simulation/airsim_missions.py orbit --radius 15 --levels 3
python simulation/airsim_missions.py lawnmower --width 40 --height 20
# watch outputs:
ros2 topic echo /inspection/detections_json
ros2 run rqt_image_view rqt_image_view /inspection/annotated
```
Mission logs go to `simulation/logs/*.json` (waypoints reached, collisions, duration).
Repeat each profile several times; stable runs with no collisions are your Objective 5 evidence.
Detections are published as JSON strings to keep dependencies minimal; switch to
`vision_msgs/Detection2DArray` if you want standard message types (check field names for your distro).

## Step 10 - Final evaluation (Phase 7, Weeks 14-16, Objective 6)
```bash
python scripts/04_train_baseline.py --model yolov8s.pt  --name bench_yolov8s
python scripts/04_train_baseline.py --model rtdetr-l.pt --name bench_rtdetr
python scripts/09_final_eval.py --models "YOLOv8m (ours)=runs/baseline_yolov8m/weights/best.pt" \
       "YOLOv8s=runs/bench_yolov8s/weights/best.pt" "RT-DETR-L=runs/bench_rtdetr/weights/best.pt"
```
Writes `reports/final_results.md` (precision, recall, F1, mAP@0.5, mAP@0.5:0.95, ms/frame, FPS).
Hybrid-system numbers come from `reports/hybrid_eval_test.json`.

## Mapping to your objectives
| Objective | Script | Evidence file |
|---|---|---|
| 1 Dataset >= 10k imgs, 5 classes | 02, 03 | `data/yolo/split_manifest.csv`, `reports/eda/` |
| 2 mAP@0.5 >= 0.75 | 04 | `reports/baseline_yolov8m.json` |
| 3 +5 pp rare-class recall | 05, 06 | `reports/hybrid_eval_*.json` |
| 4 <100 ms, mAP >= 0.80 | 07, 08 | `reports/export_*.json`, `reports/latency_*.json` |
| 5 3 simulated missions | ROS 2 + missions | `simulation/logs/*.json` |
| 6 Benchmark vs 2 methods | 09 | `reports/final_results.md` |

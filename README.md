# Autonomous Drone Inspection with Deep Learning-Based Anomaly Detection

MSc AI individual project — Dhanushri Raja (K2558193), supervisor Jamshid Dehmeshki.

Hybrid detector: **YOLOv8** finds known defect classes; a **PatchCore / Deep SVDD** anomaly model
(trained on defect-free images only) rescues low-confidence detections and flags unknown defects.
Optimised with TensorRT, wrapped in a **ROS 2** node, flown in **PX4 SITL + Gazebo** on three mission profiles.

## Layout

```
configs/classes.yaml          unified class list, rare classes, per-source class mapping
src/00_check_env.py           Phase 1  environment check
src/01_convert_codebrim.py    Phase 2  CODEBRIM XML -> YOLO
src/02_merge_datasets.py      Phase 2  merge sources, leakage-safe stratified 70/15/15 split
src/03_eda.py                 Phase 2  figures + tables for the data chapter
src/10_synthetic_rare.py      Phase 2/4 synthetic rare-class images (train split only)
src/04_train_baseline.py      Phase 3  YOLOv8 / RT-DETR / YOLO11 training + MLflow
src/05_evaluate.py            Phase 3/7 P, R, F1, mAP50, mAP50-95, speed (overall + per class)
src/anomaly.py                Phase 4  PatchCore + Deep SVDD
src/06_train_anomaly.py       Phase 4  fit + compare anomaly models (AUROC, ROC, heat-maps)
src/hybrid.py                 Phase 4  fusion rule (used offline AND in the ROS node)
src/07_hybrid_eval.py         Phase 4  Objective 3: rare-class recall, baseline vs hybrid
src/08_export_benchmark.py    Phase 5  ONNX / TensorRT FP16 / INT8 export + latency benchmark
src/09_significance.py        Phase 7  bootstrap CIs + McNemar test between two models
ros2_ws/src/drone_inspection  Phase 6  ROS 2 detector node, video replay node, launch file
missions/run_mission.py       Phase 6  tower / bridge / turbine missions via MAVSDK (PX4 SITL)
```

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121   # match your CUDA
pip install -r requirements.txt
python src/00_check_env.py

python src/01_convert_codebrim.py --images data/raw/CODEBRIM/.../images --xml data/raw/CODEBRIM/.../annotations --out data/sources/codebrim
python src/02_merge_datasets.py --source codebrim=data/sources/codebrim --source roboflow_rust=data/raw/rust \
       --negatives data/raw/SDNET2018/D/UD --out data/merged
python src/03_eda.py
python src/04_train_baseline.py --model yolov8m.pt --epochs 150 --imgsz 1024 --name baseline_v8m
python src/05_evaluate.py --weights runs/detect/baseline_v8m/weights/best.pt --split val
python src/07_hybrid_eval.py --weights runs/detect/baseline_v8m/weights/best.pt --make-normal-crops data/normal_crops
python src/06_train_anomaly.py --method patchcore --normal data/normal_crops --anomalous data/raw/SDNET2018/D/CD --out models/patchcore.pt
python src/07_hybrid_eval.py --weights runs/detect/baseline_v8m/weights/best.pt --anomaly models/patchcore.pt --split val
python src/08_export_benchmark.py --weights runs/detect/baseline_v8m/weights/best.pt --formats pt onnx
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

ROS 2 (Ubuntu 22.04 + Humble):

```bash
sudo apt install ros-humble-vision-msgs ros-humble-cv-bridge
cd ros2_ws && colcon build --symlink-install && source install/setup.bash
ros2 launch drone_inspection inspection.launch.py replay:=$HOME/drone-inspection/data/merged/test/images
```

Every script has a docstring at the top explaining what it does, how to run it and what goes in the report.

## Licences
Code: MIT. Datasets keep their own licences (CODEBRIM and SDNET2018: CC BY 4.0; Roboflow: per dataset) — record each in `DATA_LICENCES.md`.

"""Phase 1 — check the environment works before you do anything else.

    python src/00_check_env.py

Paste the output into your report appendix ("Experimental environment").
"""
import platform
import sys

print(f"Python      : {sys.version.split()[0]}  ({platform.platform()})")

try:
    import torch

    print(f"PyTorch     : {torch.__version__}")
    print(f"CUDA avail. : {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"GPU         : {torch.cuda.get_device_name(0)}")
        print(f"CUDA / cuDNN: {torch.version.cuda} / {torch.backends.cudnn.version()}")
except ImportError:
    print("PyTorch     : NOT INSTALLED -> see https://pytorch.org/get-started/locally/")

for mod in ["ultralytics", "cv2", "mlflow", "sklearn", "onnxruntime"]:
    try:
        m = __import__(mod)
        print(f"{mod:<12}: {getattr(m, '__version__', 'ok')}")
    except ImportError:
        print(f"{mod:<12}: NOT INSTALLED  (pip install -r requirements.txt)")

try:
    import tensorrt  # only present on Jetson / TensorRT machines

    print(f"TensorRT    : {tensorrt.__version__}")
except ImportError:
    print("TensorRT    : not installed (fine on your laptop; needed on the Jetson in Phase 5)")

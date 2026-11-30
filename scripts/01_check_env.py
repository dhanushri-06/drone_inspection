"""STEP 1 - verify the environment (Phase 1). Run:  python scripts/00_check_env.py"""
import importlib
import platform

print("Python:", platform.python_version())
for mod in ["torch", "torchvision", "ultralytics", "cv2", "numpy", "sklearn", "mlflow", "yaml"]:
    try:
        m = importlib.import_module(mod)
        print(f"  [ok]      {mod:12s} {getattr(m, '__version__', '')}")
    except ImportError:
        print(f"  [MISSING] {mod}")

try:
    import torch
    print("CUDA available:", torch.cuda.is_available())
    if torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0)
        print(f"GPU: {p.name}, {p.total_memory / 1e9:.1f} GB")
except ImportError:
    pass

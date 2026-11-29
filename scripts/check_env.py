"""Check Python environment, GPU CUDA availability, and required packages."""

from __future__ import annotations

import importlib
import sys

REQUIRED_PACKAGES = [
    ("torch", "PyTorch"),
    ("torchvision", "TorchVision"),
    ("transformers", "HuggingFace Transformers"),
    ("timm", "timm"),
    ("open_clip", "open-clip-torch"),
    ("safetensors", "safetensors"),
    ("underthesea", "underthesea"),
    ("pyvi", "pyvi"),
    ("sklearn", "scikit-learn"),
    ("lightgbm", "lightgbm"),
    ("pandas", "pandas"),
    ("numpy", "numpy"),
    ("scipy", "scipy"),
    ("PIL", "Pillow"),
    ("imagehash", "imagehash"),
    ("yaml", "PyYAML"),
    ("shap", "SHAP"),
    ("pytorch_grad_cam", "grad-cam"),
    ("fastapi", "FastAPI"),
    ("uvicorn", "Uvicorn"),
    ("pydantic", "Pydantic"),
    ("httpx", "httpx"),
    ("pytest", "pytest"),
]


def main() -> int:
    print(f"Python: {sys.version.split()[0]} ({sys.executable})")

    try:
        import torch

        cuda_ok = torch.cuda.is_available()
        gpu_name = torch.cuda.get_device_name(0) if cuda_ok else "N/A"
        print(f"PyTorch: {torch.__version__} | CUDA available: {cuda_ok} | GPU: {gpu_name}")
    except Exception as exc:
        print(f"PyTorch error: {exc}")

    missing: list[str] = []
    for mod_name, label in REQUIRED_PACKAGES:
        try:
            importlib.import_module(mod_name)
            print(f"  [OK] {label} ({mod_name})")
        except Exception as exc:
            print(f"  [MISSING] {label} ({mod_name}): {type(exc).__name__}")
            missing.append(label)

    print(f"\nSummary: {len(REQUIRED_PACKAGES) - len(missing)}/{len(REQUIRED_PACKAGES)} available.")
    if missing:
        print("Missing:", ", ".join(missing))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

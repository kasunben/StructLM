# StructLM — Setup & Environment

**Target Compute:** Any Linux/macOS/Windows environment with Python 3.10+ (CPU for tiny prototypes, single GPU / unified-memory accelerator for full runs).

## 1. Environment & Power Profile
- OS / Kernel:
- Accelerator backend: CPU / CUDA / ROCm / MPS
- Sustained power note: If training locally for long stretches, keep the host on a sustained power profile so thermal throttling does not skew runtimes.

## 2. Python Virtual Environment
```bash
python3 -m venv .venv
source .venv/bin/activate
python --version
pip install --upgrade pip
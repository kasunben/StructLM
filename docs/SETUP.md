# StructLM — Setup & Environment

**Target Compute:** Any Linux/macOS/Windows environment with Python 3.10+ (CPU for tiny prototypes, single GPU / unified-memory accelerator for full runs).

## 1. Environment & Power Profile
- **Reference hardware:** MacBook Pro M1 (2020), 16 GB unified memory
- **OS / Kernel:** macOS (Apple Silicon)
- **Accelerator backend:** `mps` (verified for v0.1); CPU, CUDA, and ROCm are also supported by PyTorch
- **Sustained power note:** Keep the host plugged in on a sustained power profile during longer training runs so thermal throttling does not skew runtimes.

## 2. Python Virtual Environment
```bash
python3 -m venv .venv
source .venv/bin/activate
python --version
pip install --upgrade pip
pip install -r requirements.txt
```

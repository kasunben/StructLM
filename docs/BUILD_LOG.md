# StructLM — Build Log

Living step-by-step record of execution, verification outputs, and decisions.  
*(Kept hardware-generic where possible so it stays clean for GitHub / Hugging Face.)*

**Last Updated:** December 21, 2026  
**Current Phase:** Phase 0 → Phase 1 (`StructLM-0.1-bash`)

---

## Step 0 — Environment, Python, Virtual Environment & PyTorch Setup
- **Date:** 2026-12-21
- **Status:** Passed

### 0.1 Confirm Python Installation
```bash
python3 --version
```

### 0.2 Create & Activate Virtual Environment
```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
```
*(Note: On Windows PowerShell, activate with `.venv\Scripts\Activate.ps1`.)*

### 0.3 Install PyTorch & Core Dependencies
Standard install (works for CPU, CUDA on Linux/Windows, and Apple Silicon MPS):
```bash
pip install torch datasets tokenizers numpy
```
*Alternative accelerator options:*
- **CPU-only:** `pip install torch --index-url https://download.pytorch.org/whl/cpu`
- **AMD ROCm (Linux):** Follow AMD's official ROCm PyTorch install matrix matching your OS/kernel.

### 0.4 Verify PyTorch & Accelerator Backend
```bash
python - <<'EOF'
import torch
print("torch:", torch.__version__)
print("mps available:", torch.backends.mps.is_available())
print("mps built:", torch.backends.mps.is_built())
device = "mps" if torch.backends.mps.is_available() else "cpu"
x = torch.randn(2, 3, device=device)
print("tensor device:", x.device, "shape:", x.shape)
EOF
```
- **Verified output:**
  - `torch: 2.16.0`
  - `mps available: True` | `mps built: True`
  - `tensor device: mps:0 shape: torch.Size([2, 3])`
- **Notes:** Environment is ready. Proceeding to Step 1 (repo skeleton, `.gitignore`, initial commit).

---

## Step 1 — Repo Skeleton & Initial Commit
- **Date:** 2026-12-21
- **Status:** Passed
- **Checklist:**
  - [x] Confirm folder layout (`docs/`, `data/`, `tokenizer/`, `models/`, `checkpoints/`, `scripts/`)
  - [x] Add `.gitignore` (`.venv/`, `__pycache__/`, `data/*.jsonl`, `checkpoints/*.pt`, `checkpoints/*.safetensors`, `docs/LOCAL_NOTES.md`)
  - [x] Save `docs/MASTERPLAN.md` and `docs/BUILD_LOG.md`
  - [x] `git init` & initial commit
- **Notes:**

---

## Step 2 — Data Preparation (`scripts/prepare_data.py`)
- **Date:** 2026-12-21
- **Status:** Paased
- **Dataset:** `jiacheng-ye/nl2bash` (loaded via refs/convert/parquet, columns ['nl', 'bash'])
- **Deduplication:** 9,304 unique pairs (0 missing/empty, 1 duplicate skipped)
- **Splits:** 8,374 train / 465 val / 465 test (`data/*.jsonl`)
- **Prompt contract:** `<|format|>bash<|input|>{nl}<|output|>{cmd}<|end|>`
- **Notes:** Needed `revision="refs/convert/parquet"` because modern datasets rejects legacy `nl2bash.py` scripts; explicit `nl/bash` extraction resolved the empty-row error.

---

## Step 3 — Tokenizer Training (`scripts/train_tokenizer.py`)
- **Date:**
- **Status:** Pending
- **Type:** Byte-level BPE (`vocab_size=4096`)
- **Special tokens:** `<|pad|>`, `<|format|>`, `<|input|>`, `<|output|>`, `<|end|>`
- **Output artifact:** `tokenizer/structlm_tokenizer.json`
- **Notes:**

---

## Step 4 — Model Implementation (`models/tiny_gpt.py`)
- **Date:**
- **Status:** Pending
- **Config:** `d_model=256`, `n_heads=4`, `n_layers=4`, `max_seq_len=256`, `dropout=0.1`
- **Parameter count:**
- **Notes:**

---

## Step 5 — 16-Row Overfit Sanity Check
- **Date:**
- **Status:** Pending
- **Final loss:**
- **Exact match / observation:**
- **Notes:**

---

## Step 6 — Baseline Training (`structlm-0.1-bash`)
- **Date:**
- **Status:** Pending
- **Hyperparameters:**
- **Train / Val loss summary:**
- **Checkpoint path:** `checkpoints/structlm-0.1-bash.pt`
- **Sample outputs & `bash -n` checks:**
- **Notes:**
---
language:
- en
tags:
- pytorch
- bash
- nl2bash
- causal-lm
- from-scratch
- tiny-gpt
license: mit
---

# StructLM (v0.1)

**StructLM** is a compact, decoder-only Transformer (~4.27M parameters) trained from scratch in PyTorch to translate natural-language requests into Bash commands. It is intended as an educational baseline, research artifact, and starting point for iterative improvement—**not** a production command-line assistant.

> **Safety Note:** Always inspect generated Bash commands before running them—especially commands involving file deletion, permissions, recursion, or pipelines (`rm`, `chmod`, `chown`, `find -exec`, `| sh`).

## Model Details

- **Architecture:** Custom `TinyGPT` decoder-only Transformer (`models/tiny_gpt.py` on GitHub)
- **Parameters:** ~4.27M (`d_model=256`, `n_heads=4`, `n_layers=4`, `max_seq_len=256`, `dropout=0.1`, tied embeddings)
- **Tokenizer:** Byte-level BPE, 4,096 vocabulary, 5 special tokens (`<|pad|>`, `<|format|>`, `<|input|>`, `<|output|>`, `<|end|>`)
- **Checkpoint Format:** PyTorch checkpoint (`best.pt`) paired with `config.json` (custom loader; not a `transformers.AutoModelForCausalLM` checkpoint)
- **Source Code & Masterplan:** GitHub (`structlm`, including `docs/MASTERPLAN.md` and `scripts/evaluate.py`)

## Training Data & Procedure

- **Dataset:** `jiacheng-ye/nl2bash` (Parquet revision `refs/convert/parquet`), 9,304 unique pairs split into **8,374 train / 465 val / 465 test**.
- **Prompt Template:**
  ```text
  <|format|>bash<|input|>{nl}<|output|>{cmd}<|end|>
  ```
- **Hardware & Runtime:** Apple Silicon (`mps:0`), 10 epochs (2,620 steps, batch size 32), ~11.1 minutes (`666.7s`).
- **Validation Loss:** Improved from ~`8.38` random baseline to **2.5513** (`checkpoints/best.pt`).

## Evaluation (`data/test.jsonl`, 465 samples, greedy decoding)

| Metric | Score | Notes |
| :--- | :--- | :--- |
| **Exact Match** | `7/465` (`1.51%`) | Strict string equality against reference Bash commands |
| **Base Command Match** | `358/465` (`76.99%`) | First utility/binary matches (e.g., `find`, `grep`, `df`) |
| **Bash Syntax Valid (`bash -n`)** | `432/465` (`92.90%`) | Safe parse-only syntax check; commands are not executed |

## How to Load (PyTorch + `config.json`)

Place `best.pt`, `config.json`, and `structlm_tokenizer.json` together (or point paths to your local download), and import `TinyGPT` and `TinyGPTConfig` from the GitHub repository:

```python
import json
from pathlib import Path
import torch
from tokenizers import Tokenizer
from models.tiny_gpt import TinyGPT, TinyGPTConfig

repo_dir = Path(".")
cfg_data = json.loads((repo_dir / "config.json").read_text(encoding="utf-8"))
cfg_data.pop("model_type", None)
config = TinyGPTConfig(**cfg_data)

tokenizer = Tokenizer.from_file(str(repo_dir / "structlm_tokenizer.json"))
tokenizer.no_padding()

ckpt = torch.load(repo_dir / "best.pt", map_location="cpu")
model = TinyGPT(config)
model.load_state_dict(ckpt.get("model_state_dict", ckpt))
model.eval()

prompt = "<|format|>bash<|input|>find all .txt files in the current directory<|output|>"
input_ids = torch.tensor([tokenizer.encode(prompt).ids], dtype=torch.long)
out_ids = model.generate(input_ids, max_new_tokens=64, temperature=0.0, eos_token_id=tokenizer.token_to_id("<|end|>"))
print(tokenizer.decode(out_ids[0].tolist(), skip_special_tokens=False))
```

## Limitations & Known Failure Modes

- **Low exact-match rate:** Exact paths, quoting styles, and equivalent pipelines frequently diverge from ground truth.
- **Literal & flag drift:** Small capacity causes occasional dataset clichés or off-by-one arguments (for example, generating `find . -name "*.php" -exec grep -l "string" {} \;` for Python `TODO` searches, `df` without `-h`, or `find /var/log -size +10M` for `100M`).
- **Scope:** English prompts mapped to Bash only; no multi-turn context, OS-specific flag guarantees, or built-in execution safety checks.
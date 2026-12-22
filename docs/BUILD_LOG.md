# StructLM — Build Log

Living step-by-step record of execution, verification outputs, and decisions. 

**Reference hardware:** MacBook Pro M1 (2020), 16 GB unified memory (`mps` backend) \
**Last Updated:** December 22, 2026  
**Current Phase:** Phase 1 Complete (`v0.1` released) → Phase 2 in progress (`v0.2` Data + Eval) 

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
  - [x] Confirm folder layout (`docs/`, `data/`, `tokenizer/`, `models/`, `checkpoints/`, `scripts/`, `huggingface/`)
  - [x] Add `.gitignore` (`.venv/`, `myenv/`, `__pycache__/`, `data/*.jsonl`, `checkpoints/*.pt`, `checkpoints/*.safetensors`, `docs/LOCAL_NOTES.md`)
  - [x] Add `LICENSE` (MIT), `README.md`, `config.json`, `docs/SETUP.md`, and `docs/BUILD_LOG.md`
  - [x] Add `requirements.txt` (pending polish commit)
  - [x] `git init` & initial release commit (`v0.1`)
- **Notes:** Verified `myenv/`, `.venv/`, and `checkpoints/best.pt` are excluded from version control via `.gitignore`.

---

## Step 2 — Data Preparation (`scripts/prepare_data.py`)
- **Date:** 2026-12-21
- **Status:** Passed
- **Dataset:** `jiacheng-ye/nl2bash` (loaded via `refs/convert/parquet`, columns `['nl', 'bash']`)
- **Deduplication:** 9,304 unique pairs (0 missing/empty, 1 duplicate skipped)
- **Splits:** 8,374 train / 465 val / 465 test (`data/*.jsonl`)
- **Prompt contract:** `<|format|>bash<|input|>{nl}<|output|>{cmd}<|end|>`
- **Notes:** Needed `revision="refs/convert/parquet"` because modern `datasets` rejects legacy `nl2bash.py` scripts; explicit `nl/bash` extraction resolved the empty-row error.

---

## Step 3 — Tokenizer Training (`scripts/train_tokenizer.py`)
- **Date:** 2026-12-21
- **Status:** Passed
- **Type:** Byte-level BPE (`vocab_size=4096`)
- **Special tokens:** `<|pad|>`, `<|format|>`, `<|input|>`, `<|output|>`, `<|end|>`
- **Output artifact:** `tokenizer/structlm_tokenizer.json`
- **Notes:** Verified `pad_token_id` (`0`) matches `config.json`.

---

## Step 4 — Model Implementation (`models/tiny_gpt.py`)
- **Date:** 2026-12-21
- **Status:** Passed
- **Config:** `d_model=256`, `n_heads=4`, `n_layers=4`, `max_seq_len=256`, `dropout=0.1`
- **Parameter count:** 4.27M parameters
- **Notes:** Decoder-only Transformer baseline implemented in PyTorch.

---

## Step 5 — 16-Row Overfit Sanity Check
- **Date:** 2026-12-21
- **Status:** Passed
- **Final loss:** `0.1200` (300 steps, AdamW `lr=3e-3`, `dropout=0.0`, `mps` backend; trajectory: `8.3788` → `4.0730` → `2.8356` → `0.2285` → `0.1200`)
- **Exact match / observation:** Verified overfitting on the first 16 training examples using `TinyGPTConfig` from `config.json`.
- **Notes:** Re-run during v0.1 polish pass on MacBook Pro M1 (2020), 16 GB RAM.

---

## Step 6 — Baseline Training (`StructLM v0.1`)
- **Date:** 2026-12-21
- **Status:** Passed
- **Hyperparameters:** `scripts/train.py` defaults: 10 epochs, batch size 32, AdamW `lr=3e-4` → `3e-5` (cosine, 5% warmup), weight decay `0.1`, grad clip `1.0`, seed `42`
- **Train / Val loss summary:** best validation loss `2.5513` at the final step (`2620`), covering request and command tokens together
- **Checkpoint path:** `checkpoints/best.pt` (excluded from Git via `.gitignore`)
- **Sample outputs & `bash -n` checks:** Saved in `docs/eval_v0_1.json`
- **Notes:**

---

## Step 7 — Evaluation (`scripts/evaluate.py`)
- **Date:** 2026-12-21
- **Status:** Passed
- **Evaluation set:** 465 test samples
- **Results (`docs/eval_v0_1.json`):**
  - Exact match: `1.51%`
  - Base command match: `76.99%`
  - Syntax validity (`bash -n`): `92.90%`
- **Release status:** Tagged `v0.1` and pushed to `kasunben/StructLM`.

## v0.2 Step 1 — v0.1 Full Error Analysis (`n = 465`)

Added `--save-all` to `scripts/evaluate.py` to export all 465 test predictions to `outputs/v01_eval_full.json` (kept `outputs/` untracked/gitignored), then ran `scripts/error_analysis_v01.py`.

| Bucket | Count | Share |
| --- | ---: | ---: |
| `wrong_flags_or_options` | 289 | 62.15% |
| `wrong_base_command` | 107 | 23.01% |
| `args_or_pipeline_diff` | 31 | 6.67% |
| `path_or_placeholder_mismatch` | 28 | 6.02% |
| `exact_match` | 7 | 1.51% |
| `equivalent_formatting` | 3 | 0.65% |

Key takeaways for `v0.2`:
- Flag/option drift (~62%) and base-command misses (~23%) dominate; quoting/flag equivalence (`0.65%`) is only a minor share of misses.
- Model exhibits template drift, repetition loops on `ssh`/pipelines, and numeric/path argument drift.
- Prioritizing data cleaning/deduplication + upgraded eval (normalized match, flag F1) ahead of scaling `TinyGPT`.

## v0.2 Step 2 — Upgraded Evaluation Metrics (`n = 465`)

Added partial-credit and normalization metrics to `scripts/evaluate.py` while keeping the original `v0.1` metrics for direct comparison:
- `normalized_match`: exact match after collapsing whitespace, normalizing quotes, and sorting short flags
- `flag_f1`: F1 overlap on command flags/options
- `token_f1`: F1 overlap across command tokens

### v0.1 Baseline Under v0.2 Rubric

| Metric | `v0.1` Score (`n = 465`) | Notes |
| --- | ---: | --- |
| **Exact match** | `7/465` (`1.51%`) | Strict character-for-character match |
| **Normalized match** | `10/465` (`2.15%`) | +3 matches (`+0.64%`) from quote/space/flag-order normalization |
| **Base command match** | `358/465` (`76.99%`) | Strong at selecting the main command |
| **Bash syntax valid** | `432/465` (`92.90%`) | Strong shell syntax validity |
| **Avg flag F1** | `0.4277` | Tracks partial credit on the main `v0.1` bottleneck (flags/options) |
| **Avg token F1** | `0.4346` | Overall token overlap with target commands |

Raw report saved to `outputs/v01_eval_v2metrics.json` (gitignored).

## v0.2 Step 3 — Dataset Audit & Cleaning (`data/train_clean.jsonl`)

Audited `train` (8,374), `val` (465), and `test` (465) with `scripts/audit_data.py`:
- Zero empty rows, zero exact `(nl, cmd)` duplicates, and zero exact train/val or train/test overlap.
- Found 14 syntax-invalid rows in `train.jsonl` (curly quotes, `find` parentheses, and `|&` pipes), all in `train`.

Added `scripts/clean_train.py` to normalize curly quotes, rewrite `|&` to `2>&1 |`, escape unescaped `find` grouping parens, and verify with `bash -n`:
- Output: `data/train_clean.jsonl` (`8,374` kept, `14` repaired, `0` dropped; `val` and `test` left untouched).
- Validity was checked with macOS Bash 3.2, which rejects `|&`; those rows are valid in Bash 4+.

**Correction (2026-12-22):** The original script updated only `cmd`, not the `text` field that `scripts/train.py` reads, so none of the 14 repairs reached training. It also escaped a paren inside a quoted `grep` pattern (`'main('` → `'main\('`). Both are fixed: repairs now update `text` too, stop as soon as the command parses, and leave quoted parens alone. The regenerated file has 14 changed `cmd` values, 14 matching `text` changes, and 0 `text`/`cmd` mismatches across 8,374 rows.

## v0.2 Step 4 — Retraining & Evaluation Investigation (Invalid: Same Data as `v0.1`)

> **Corrected 2026-12-22:** This run did not test the data cleaning. Its training text was identical to `v0.1`.

Trained `v0.2` on the original `data/train_clean.jsonl` (8,374 rows; repairs present in `cmd` only) and evaluated `checkpoints/v02/best.pt` on `data/test.jsonl` (465 rows):

- **Validation loss:** Dropped steadily from `4.1552` to `2.5513` (epoch 10, step 2620, `662.2s` on MPS).
- **Test metrics (`outputs/v02_eval.json`):** Identical to `v0.1` (`outputs/v01_eval_v2metrics.json`):
  - Exact match: `7/465` (`1.51%`)
  - Normalized match: `10/465` (`2.15%`)
  - Base command match: `358/465` (`76.99%`)
  - Syntax valid: `432/465` (`92.90%`)
  - Avg flag F1: `0.4277` | Avg token F1: `0.4346`
- **Prediction diff:** `0 / 465` differences vs `v0.1`.
- **Root cause:** `clean_train.py` repaired `cmd` but left `text` unchanged, and `train.py` trains on `text`. Both runs therefore used the same training text, seed (`42`), row order, and step count (`2620`). The small remaining weight difference (max `token_emb.weight` diff `6.90e-06`) is probably MPS floating-point nondeterminism.
- **Takeaway:** The effect of the 14 repairs is still untested; `checkpoints/v02/best.pt` is effectively a rerun of `v0.1`. With only `0.17%` of `train` affected, a large metric change is unlikely, so the next iteration still needs a stronger lever (e.g., different schedule, deduplication, or target normalization).

## v0.2 Step 5 — Grouped Splits & Retrained `v0.1` Baseline (2026-12-22)

The random `v0.1` splits had no exact duplicate pairs across splits, but 165/465 test rows and 182/465 val rows shared a command or a normalized request with `train`.

`scripts/prepare_data.py` now links rows that share a request (ignoring case and punctuation) or a command (ignoring quoting, spacing, and short-flag order), directly or through other rows, and keeps each linked group in one split. It fails if any overlap remains. The 9,304 rows form 6,795 groups (largest: 43), split 8,374 / 465 / 465 as before. `--split-mode random` reproduces the `v0.1` splits exactly.

The `v0.1` recipe was rerun on the grouped splits with default settings, uncleaned commands, seed `42`, and a tokenizer retrained on the new `train` rows:

```bash
python scripts/prepare_data.py --out-dir data/grouped
python scripts/train_tokenizer.py --train-file data/grouped/train.jsonl --out checkpoints/v01_grouped/tokenizer.json
python -m scripts.train --train-file data/grouped/train.jsonl --val-file data/grouped/val.jsonl --tokenizer checkpoints/v01_grouped/tokenizer.json --out-dir checkpoints/v01_grouped
python -m scripts.evaluate --test-file data/grouped/test.jsonl --checkpoint checkpoints/v01_grouped/best.pt --tokenizer checkpoints/v01_grouped/tokenizer.json --save-all --report-out outputs/v01_grouped_test.json
```

| Metric | `v0.1`, random test | Baseline, grouped test | Baseline, grouped val |
| --- | ---: | ---: | ---: |
| Exact match | `7/465` (`1.51%`) | `8/465` (`1.72%`) | `17/465` (`3.66%`) |
| Normalized match | `10/465` (`2.15%`) | `8/465` (`1.72%`) | `20/465` (`4.30%`) |
| Base command match | `358/465` (`76.99%`) | `367/465` (`78.92%`) | `372/465` (`80.00%`) |
| Always answering `find` | `66.67%` | `65.81%` | `66.67%` |
| Base match, non-`find` rows | `55/155` (`35.48%`) | `64/159` (`40.25%`) | `65/155` (`41.94%`) |
| Bash syntax valid | `432/465` (`92.90%`) | `430/465` (`92.47%`) | `432/465` (`92.90%`) |
| Avg flag F1 | `0.4277` | `0.4105` | `0.4167` |
| Avg token F1 | `0.4346` | `0.4168` | `0.4331` |

Best validation loss was `2.6137` at the final step (`2620`, `714.6s` on MPS); on command tokens only it was `2.3797`. For `v0.1` on its own val split, these were `2.5513` and `2.2436`.

- **Overlap had little effect on the overall scores.** Flag and token F1 fell by about `0.02`, and the other metrics moved by a few rows either way. In `v0.1`, overlapping rows scored far higher than the rest (flag F1 `0.56` vs `0.35`), but that gap mostly did not carry over, which suggests those rows were also easier.
- **Caveat:** this is one seed, and the two columns use different test rows, so small differences are not meaningful. Exact match differs by 9 rows between val and test for the same model.
- **From here:** compare experiments with this baseline on the grouped **val** split, and keep **test** for releases.

## v0.2 Step 6 — Three Experiments on the Grouped Splits (2026-12-22)

Each experiment changes one thing from the previous run. All use seed `42`, uncleaned commands, and the grouped **val** split; **test** was not used.

1. **Tokenizer:** `scripts/train_tokenizer.py` now includes all 256 byte symbols. Before, 122 were missing and encoded as `<|pad|>`, which corrupted text such as `日本`.
2. **Prompt-loss masking:** experiment 1 plus `--mask-prompt-loss`, so only command tokens and `<|end|>` count toward the loss.
3. **Longer training:** experiment 2 plus `--epochs 30`.

```bash
python scripts/train_tokenizer.py --train-file data/grouped/train.jsonl --out checkpoints/exp1_tokenizer/tokenizer.json
python -m scripts.train --train-file data/grouped/train.jsonl --val-file data/grouped/val.jsonl --tokenizer checkpoints/exp1_tokenizer/tokenizer.json --out-dir checkpoints/exp3_long --mask-prompt-loss --epochs 30
python -m scripts.evaluate --test-file data/grouped/val.jsonl --checkpoint checkpoints/exp3_long/best.pt --tokenizer checkpoints/exp1_tokenizer/tokenizer.json --save-all --report-out outputs/exp3_long_val.json
```

| Val metric (`n = 465`) | Baseline | 1: Tokenizer | 2: + Masking | 3: + 30 epochs |
| --- | ---: | ---: | ---: | ---: |
| Exact match | `17` (`3.66%`) | `13` (`2.80%`) | `24` (`5.16%`) | `33` (`7.10%`) |
| Normalized match | `20` (`4.30%`) | `18` (`3.87%`) | `27` (`5.81%`) | `38` (`8.17%`) |
| Base command match | `372` (`80.00%`) | `369` (`79.35%`) | `374` (`80.43%`) | `369` (`79.35%`) |
| Base match, non-`find` rows | `65/155` | `62/155` | `69/155` | `72/155` |
| Bash syntax valid | `432` (`92.90%`) | `425` (`91.40%`) | `416` (`89.46%`) | `429` (`92.26%`) |
| Avg flag F1 | `0.4167` | `0.4240` | `0.4806` | `0.4924` |
| Avg token F1 | `0.4331` | `0.4294` | `0.4723` | `0.4961` |
| Best checkpoint step | `2620` | `2600` | `2600` | `3400` of `7860` |

Paired bootstrap over val rows (95% intervals):

- **Tokenizer:** every interval includes zero, so there is no clear effect on scores. Kept because it no longer loses characters.
- **Masking:** clear gains in exact match (`+0.9` to `+3.9` points), flag F1 (`+0.028` to `+0.086`), and token F1 (`+0.028` to `+0.058`).
- **30 epochs vs masking alone:** gains in exact match (`+0.2` to `+3.9` points) and token F1 (`+0.007` to `+0.041`); the flag F1 change is unclear.
- **All three vs baseline:** exact match `+1.5` to `+5.6` points, flag F1 `+0.043` to `+0.109`, and token F1 `+0.044` to `+0.083`. Base command match and syntax validity show no clear change.

In experiment 3, command loss reached its minimum of `2.1991` at step `3400` (epoch 13), then rose to `2.3506` by step `7860` while training loss kept falling. The 10-epoch schedule stopped too early, and 30 epochs overfits.

**Caveats:** the table above is one seed (see the repeat below), and the intervals cover row sampling only. The same val rows were used to select checkpoints and compare experiments, so these scores may be slightly optimistic.

### Seed 43 repeat (2026-12-22)

Reran the baseline and experiment 3 with `--seed 43`; data and tokenizers were unchanged.

| Val metric (`n = 465`) | Baseline, 42 | Baseline, 43 | Exp 3, 42 | Exp 3, 43 | Mean gain (95% interval) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Exact match | `17` | `13` | `33` | `25` (`5.38%`) | `+3.0` points (`+1.5` to `+4.6`) |
| Normalized match | `20` | `16` | `38` | `32` (`6.88%`) | `+3.7` points (`+2.0` to `+5.4`) |
| Base command match | `372` | `363` | `369` | `372` (`80.00%`) | `+0.6` points (`-2.0` to `+3.2`) |
| Base match, non-`find` rows | `65/155` | `57/155` | `72/155` | `82/155` | not computed |
| Bash syntax valid | `432` | `435` | `429` | `430` (`92.47%`) | `-0.9` points (`-3.0` to `+1.3`) |
| Avg flag F1 | `0.4167` | `0.4266` | `0.4924` | `0.4722` | `+0.061` (`+0.034` to `+0.088`) |
| Avg token F1 | `0.4331` | `0.4405` | `0.4961` | `0.4990` | `+0.061` (`+0.045` to `+0.076`) |
| Best checkpoint step | `2620` | `2600` | `3400` | `4200` | |

- **The gain repeats, but is smaller for some metrics.** With seed 43 alone, the gains in exact match (`+2.6` points), normalized match (`+3.4`), flag F1 (`+0.046`), and token F1 (`+0.059`) all have intervals above zero.
- **One preset target was missed.** Before the run, the bar was flag F1 and token F1 of about `0.48` and clearly more than 17 exact matches. Flag F1 reached `0.4722`; the other two passed.
- **Best training length:** command loss bottomed at `2.2218` (step `4200`, epoch 17) and ended at `2.3211`. Both seeds were at their best around epochs 13 to 17.
- Intervals resample val rows and average the two seeds; two seeds are too few to measure seed variance well.

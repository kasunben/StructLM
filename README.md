# StructLM

A compact, decoder-only Transformer (~4.27M parameters) trained from scratch in PyTorch to translate natural-language requests into Bash commands using `jiacheng-ye/nl2bash`.

> **Safety Note:** Always inspect generated Bash commands before running them—especially commands involving deletion, permissions, or system changes (`rm`, `chmod`, `chown`, `find -exec`, pipelines).

## Architecture & Training Summary

| Component | Details |
| :--- | :--- |
| **Dataset** | `jiacheng-ye/nl2bash` (Parquet revision `refs/convert/parquet`), 9,304 unique pairs: 8,374 train / 465 val / 465 test |
| **Prompt Format** | `<\|format\|>bash<\|input\|>{nl}<\|output\|>{cmd}<\|end\|>` |
| **Tokenizer** | Byte-level BPE, 4,096 vocab, 5 special tokens (`<\|pad\|>`, `<\|format\|>`, `<\|input\|>`, `<\|output\|>`, `<\|end\|>`) |
| **Model (`TinyGPT`)** | `d_model=256`, `n_heads=4`, `n_layers=4`, `max_seq_len=256`, `dropout=0.1`, tied embeddings (~4.27M params) |
| **Hardware & Runtime** | Apple Silicon (`mps:0`), 10 epochs (2,620 steps, batch size 32), ~11.1 min (`666.7s`) |
| **Validation Loss** | `8.38` initial random baseline $\rightarrow$ **2.5513** best (`checkpoints/best.pt`) |

## Repository Layout

```text
structlm/
├── checkpoints/          # Local training artifacts (gitignored): best.pt, last.pt
├── data/                 # Prepared splits: train.jsonl, val.jsonl, test.jsonl
├── docs/                 # Build notes and experiment logs
├── models/
│   └── tiny_gpt.py       # Decoder-only Transformer implementation
├── scripts/
│   ├── prepare_data.py   # Dataset cleaning, deduplication, splitting, formatting
│   ├── train_tokenizer.py# 4,096-vocab BPE tokenizer training
│   ├── train.py          # MPS/CPU training loop with cosine LR and checkpointing
│   └── generate.py       # CLI inference script
└── tokenizer/
    └── structlm_tokenizer.json
```

## Quickstart

### 1. Environment
Create and activate a virtual environment, then install PyTorch and `tokenizers` (pin `tokenizers<1.0` if using the `ByteLevel` pre-tokenizer/decoder API from `scripts/train_tokenizer.py`).

### 2. Prepare Data & Tokenizer
```bash
python scripts/prepare_data.py
python scripts/train_tokenizer.py
```

### 3. Train (`mps` / `cpu`)
```bash
python -m scripts.train --epochs 10 --batch-size 32 --lr 3e-4 --eval-every 200
```

### 4. Generate Commands
```bash
python -m scripts.generate --temperature 0.0 --max-new-tokens 64
```

## Sample Outputs (`checkpoints/best.pt`, Greedy Decoding)

- `find all .txt files in the current directory` $\rightarrow$ `find . -name "*.txt"`
- `count the number of lines in access.log` $\rightarrow$ `cat *.log | wc -l`
- `print disk usage in human readable format` $\rightarrow$ `df`
- `find files larger than 100M in /var/log` $\rightarrow$ `find /var/log -size +10M`

Small models trained on ~8.3k examples capture common CLI idioms well, but can drift on exact flags, paths, or rare literals.

## Model Weights & Tokenizer
The `v0.1` checkpoint (`best.pt`), config, tokenizer, and model card are hosted on Hugging Face:
- Model repo: https://huggingface.co/kasunben/StructLM (tag `v0.1`)

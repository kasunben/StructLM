"""Train StructLM's TinyGPT model on prepared JSONL splits."""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Dataset
from tokenizers import Tokenizer

from models.tiny_gpt import TinyGPT, TinyGPTConfig


class JsonlCausalDataset(Dataset):
    """Tokenizes JSONL prompt rows into shifted (input_ids, targets) pairs."""

    def __init__(self, jsonl_path: Path, tokenizer: Tokenizer, max_seq_len: int, pad_id: int, mask_prompt: bool = False) -> None:
        self.samples: list[list[int]] = []
        self.max_seq_len = max_seq_len
        self.pad_id = pad_id
        # With mask_prompt, only tokens after <|output|> (the command and <|end|>) count toward loss.
        self.output_id = tokenizer.token_to_id("<|output|>") if mask_prompt else None

        with jsonl_path.open("r", encoding="utf-8") as f:
            for line in f:
                row = json.loads(line)
                text = row.get("text")
                if not text:
                    continue
                ids = tokenizer.encode(text).ids
                # Keep room for at least one shifted target token.
                if len(ids) < 2:
                    continue
                self.samples.append(ids[: max_seq_len + 1])

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        ids = self.samples[idx]
        x = ids[:-1]
        y = ids[1:]
        if self.output_id is not None:
            prompt_len = ids.index(self.output_id) if self.output_id in ids else len(y)
            y = [self.pad_id] * prompt_len + y[prompt_len:]

        # Pad to fixed length for simple, predictable MPS batches.
        pad_len = self.max_seq_len - len(x)
        if pad_len > 0:
            x = x + [self.pad_id] * pad_len
            y = y + [self.pad_id] * pad_len

        return torch.tensor(x, dtype=torch.long), torch.tensor(y, dtype=torch.long)


def select_device(requested: str) -> torch.device:
    if requested == "auto":
        if torch.backends.mps.is_available():
            return torch.device("mps")
        if torch.cuda.is_available():
            return torch.device("cuda")
        return torch.device("cpu")
    return torch.device(requested)


def get_cosine_lr(step: int, total_steps: int, warmup_steps: int, base_lr: float, min_lr: float) -> float:
    if step < warmup_steps:
        return base_lr * float(step + 1) / float(max(1, warmup_steps))
    if step >= total_steps:
        return min_lr
    progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_lr + (base_lr - min_lr) * cosine


@torch.no_grad()
def evaluate(model: TinyGPT, loader: DataLoader, device: torch.device) -> float:
    model.eval()
    total_loss = 0.0
    total_batches = 0

    for x, y in loader:
        x = x.to(device)
        y = y.to(device)
        _, loss = model(x, y)
        total_loss += float(loss.item())
        total_batches += 1

    model.train()
    return total_loss / max(1, total_batches)


def save_checkpoint(
    path: Path,
    model: TinyGPT,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    step: int,
    val_loss: float,
    config: TinyGPTConfig,
    run_args: dict[str, object],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "epoch": epoch,
            "step": step,
            "val_loss": val_loss,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "config": config.__dict__,
            "run_args": run_args,
        },
        path,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Train StructLM TinyGPT.")
    parser.add_argument("--train-file", type=Path, default=Path("data/train.jsonl"))
    parser.add_argument("--val-file", type=Path, default=Path("data/val.jsonl"))
    parser.add_argument("--tokenizer", type=Path, default=Path("tokenizer/structlm_tokenizer.json"))
    parser.add_argument("--out-dir", type=Path, default=Path("checkpoints"))
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--min-lr", type=float, default=3e-5)
    parser.add_argument("--warmup-ratio", type=float, default=0.05)
    parser.add_argument("--weight-decay", type=float, default=0.1)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--eval-every", type=int, default=200)
    parser.add_argument("--max-seq-len", type=int, default=256)
    parser.add_argument("--d-model", type=int, default=256)
    parser.add_argument("--n-heads", type=int, default=4)
    parser.add_argument("--n-layers", type=int, default=4)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument(
        "--mask-prompt-loss",
        action="store_true",
        help="Train on, and select checkpoints by, command-token loss only.",
    )
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    device = select_device(args.device)

    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    # Disable automatic padding during encode; Dataset handles explicit shifting & padding.
    tokenizer.no_padding()

    pad_id = tokenizer.token_to_id("<|pad|>")
    if pad_id is None:
        raise ValueError("Tokenizer is missing required <|pad|> token.")

    train_ds = JsonlCausalDataset(args.train_file, tokenizer, args.max_seq_len, pad_id, args.mask_prompt_loss)
    val_ds = JsonlCausalDataset(args.val_file, tokenizer, args.max_seq_len, pad_id, args.mask_prompt_loss)
    # Always report command-only loss so masked and unmasked runs can be compared.
    val_cmd_ds = JsonlCausalDataset(args.val_file, tokenizer, args.max_seq_len, pad_id, mask_prompt=True)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, drop_last=False)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, drop_last=False)
    # Iterating a DataLoader draws from its generator; a separate one keeps the training order unchanged.
    val_cmd_loader = DataLoader(
        val_cmd_ds, batch_size=args.batch_size, shuffle=False, drop_last=False, generator=torch.Generator()
    )

    cfg = TinyGPTConfig(
        vocab_size=tokenizer.get_vocab_size(),
        d_model=args.d_model,
        n_heads=args.n_heads,
        n_layers=args.n_layers,
        max_seq_len=args.max_seq_len,
        dropout=args.dropout,
        pad_token_id=pad_id,
        tie_weights=True,
    )
    model = TinyGPT(cfg).to(device)

    # Decay weight matrices, not 1D norms/biases/embeddings if desired; simple split below.
    decay_params, no_decay_params = [], []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if param.ndim < 2 or "ln" in name or "emb" in name:
            no_decay_params.append(param)
        else:
            decay_params.append(param)

    optimizer = torch.optim.AdamW(
        [
            {"params": decay_params, "weight_decay": args.weight_decay},
            {"params": no_decay_params, "weight_decay": 0.0},
        ],
        lr=args.lr,
        betas=(0.9, 0.95),
    )

    total_steps = args.epochs * len(train_loader)
    warmup_steps = int(total_steps * args.warmup_ratio)

    print(
        f"Device={device} | Params={model.count_parameters():,} | "
        f"Train={len(train_ds)} | Val={len(val_ds)} | TotalSteps={total_steps}"
    )

    run_args = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    best_val_loss = float("inf")
    step = 0
    start_time = time.time()

    for epoch in range(1, args.epochs + 1):
        model.train()
        for x, y in train_loader:
            lr = get_cosine_lr(step, total_steps, warmup_steps, args.lr, args.min_lr)
            for group in optimizer.param_groups:
                group["lr"] = lr

            x = x.to(device)
            y = y.to(device)

            optimizer.zero_grad(set_to_none=True)
            _, loss = model(x, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            optimizer.step()

            step += 1

            if step % args.eval_every == 0 or step == total_steps:
                val_loss = evaluate(model, val_loader, device)
                val_cmd_loss = evaluate(model, val_cmd_loader, device)
                elapsed = time.time() - start_time
                print(
                    f"epoch={epoch}/{args.epochs} step={step}/{total_steps} "
                    f"lr={lr:.6f} train_loss={loss.item():.4f} val_loss={val_loss:.4f} "
                    f"val_cmd_loss={val_cmd_loss:.4f} "
                    f"elapsed={elapsed:.1f}s"
                )
                save_checkpoint(args.out_dir / "last.pt", model, optimizer, epoch, step, val_loss, cfg, run_args)
                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    save_checkpoint(args.out_dir / "best.pt", model, optimizer, epoch, step, val_loss, cfg, run_args)

    print(f"Training complete. Best val_loss={best_val_loss:.4f}")


if __name__ == "__main__":
    main()

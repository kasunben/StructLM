"""Run natural-language to Bash inference using a trained StructLM checkpoint."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from tokenizers import Tokenizer

from models.tiny_gpt import TinyGPT, TinyGPTConfig


def select_device(requested: str) -> torch.device:
    if requested == "auto":
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(requested)


def load_model(checkpoint_path: Path, pad_token_id: int, device: torch.device) -> TinyGPT:
    checkpoint = torch.load(checkpoint_path, map_location=device)
    cfg_dict = dict(checkpoint.get("config", {}))
    cfg_dict.setdefault("pad_token_id", pad_token_id)

    valid_keys = TinyGPTConfig.__dataclass_fields__.keys()
    filtered_cfg = {k: v for k, v in cfg_dict.items() if k in valid_keys}
    config = TinyGPTConfig(**filtered_cfg)

    model = TinyGPT(config).to(device)
    state_dict = checkpoint.get("model_state_dict", checkpoint)
    model.load_state_dict(state_dict)
    model.eval()
    return model


def build_prompt(nl: str) -> str:
    return f"<|format|>bash<|input|>{nl.strip()}<|output|>"


def extract_command(decoded: str, prompt: str) -> str:
    body = decoded[len(prompt) :] if decoded.startswith(prompt) else decoded
    for stop_tag in ("<|end|>", "<|pad|>"):
        if stop_tag in body:
            body = body.split(stop_tag, 1)[0]
    return body.strip()


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Bash commands with StructLM.")
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/best.pt"))
    parser.add_argument("--tokenizer", type=Path, default=Path("tokenizer/structlm_tokenizer.json"))
    parser.add_argument("--prompt", type=str, action="append", help="Natural-language request (repeatable).")
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--show-raw", action="store_true", help="Also print the decoded prompt + completion.")
    args = parser.parse_args()

    device = select_device(args.device)
    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    tokenizer.no_padding()

    pad_id = tokenizer.token_to_id("<|pad|>")
    end_id = tokenizer.token_to_id("<|end|>")
    if pad_id is None:
        raise ValueError("Tokenizer is missing required <|pad|> token.")

    model = load_model(args.checkpoint, pad_token_id=pad_id, device=device)

    prompts = args.prompt or [
        "find all .txt files in the current directory",
        "count the number of lines in access.log",
        "print disk usage in human readable format",
        "search for TODO inside all python files",
    ]

    for nl in prompts:
        prompt_text = build_prompt(nl)
        input_ids = torch.tensor([tokenizer.encode(prompt_text).ids], dtype=torch.long, device=device)

        # Guard against exceeding context window during autoregressive decoding.
        max_prompt_len = model.config.max_seq_len - 1
        if input_ids.size(1) > max_prompt_len:
            input_ids = input_ids[:, -max_prompt_len:]

        budget = min(args.max_new_tokens, model.config.max_seq_len - input_ids.size(1))
        out_ids = model.generate(
            input_ids,
            max_new_tokens=max(1, budget),
            temperature=args.temperature,
            top_k=args.top_k if args.top_k > 0 else None,
            eos_token_id=end_id,
        )

        decoded = tokenizer.decode(out_ids[0].tolist(), skip_special_tokens=False)
        cmd = extract_command(decoded, prompt_text)

        print(f"NL : {nl}")
        print(f"CMD: {cmd}")
        if args.show_raw:
            print(f"RAW: {decoded}")
        print("-" * 60)


if __name__ == "__main__":
    main()
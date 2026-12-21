"""Evaluate a trained StructLM checkpoint on a JSONL test split and optionally export config.json."""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

import torch
from tokenizers import Tokenizer

from models.tiny_gpt import TinyGPT, TinyGPTConfig

import re
import shlex
from collections import Counter


def select_device(requested: str) -> torch.device:
    if requested == "auto":
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(requested)


def load_model_and_config(
    checkpoint_path: Path, pad_token_id: int, device: torch.device
) -> tuple[TinyGPT, TinyGPTConfig]:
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
    return model, config


def parse_row(row: dict) -> tuple[str, str]:
    if "nl" in row and "cmd" in row:
        return str(row["nl"]).strip(), str(row["cmd"]).strip()
    text = str(row.get("text", ""))
    nl = ""
    cmd = ""
    if "<|input|>" in text and "<|output|>" in text:
        nl = text.split("<|input|>", 1)[1].split("<|output|>", 1)[0].strip()
        tail = text.split("<|output|>", 1)[1]
        cmd = tail.split("<|end|>", 1)[0].strip()
    return nl, cmd


def build_prompt(nl: str) -> str:
    return f"<|format|>bash<|input|>{nl.strip()}<|output|>"


def extract_command(decoded: str, prompt: str) -> str:
    body = decoded[len(prompt) :] if decoded.startswith(prompt) else decoded
    for stop_tag in ("<|end|>", "<|pad|>"):
        if stop_tag in body:
            body = body.split(stop_tag, 1)[0]
    return body.strip()


def base_command(cmd: str) -> str:
    tokens = cmd.strip().split()
    return tokens[0] if tokens else ""


def check_bash_syntax(cmd: str) -> bool:
    if not cmd.strip():
        return False
    try:
        proc = subprocess.run(
            ["bash", "-n", "-c", cmd],
            capture_output=True,
            text=True,
            timeout=2.0,
            check=False,
        )
        return proc.returncode == 0
    except (OSError, subprocess.SubprocessError):
        return False


def tokenize_cmd(cmd: str) -> list[str]:
    cmd = cmd.strip()
    if not cmd:
        return []
    try:
        return shlex.split(cmd)
    except ValueError:
        return cmd.split()


def normalize_cmd(cmd: str) -> str:
    tokens = tokenize_cmd(cmd)
    norm = []
    for tok in tokens:
        if re.fullmatch(r"-[A-Za-z]{2,}", tok):
            norm.append("-" + "".join(sorted(tok[1:])))
        else:
            norm.append(tok)
    return " ".join(norm)


def extract_flags(tokens: list[str]) -> set[str]:
    return {t for t in tokens if t.startswith("-") and t != "-"}


def f1_score_sets(pred_items: set[str], ref_items: set[str]) -> float:
    if not pred_items and not ref_items:
        return 1.0
    if not pred_items or not ref_items:
        return 0.0
    overlap = len(pred_items & ref_items)
    if overlap == 0:
        return 0.0
    precision = overlap / len(pred_items)
    recall = overlap / len(ref_items)
    return 2 * precision * recall / (precision + recall)


def token_f1(pred_tokens: list[str], ref_tokens: list[str]) -> float:
    if not pred_tokens and not ref_tokens:
        return 1.0
    if not pred_tokens or not ref_tokens:
        return 0.0
    overlap = sum((Counter(pred_tokens) & Counter(ref_tokens)).values())
    if overlap == 0:
        return 0.0
    precision = overlap / len(pred_tokens)
    recall = overlap / len(ref_tokens)
    return 2 * precision * recall / (precision + recall)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate StructLM on a test JSONL split.")
    parser.add_argument("--test-file", type=Path, default=Path("data/test.jsonl"))
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/best.pt"))
    parser.add_argument("--tokenizer", type=Path, default=Path("tokenizer/structlm_tokenizer.json"))
    parser.add_argument("--export-config", type=Path, default=None, help="Optional path to write config.json.")
    parser.add_argument("--report-out", type=Path, default=None, help="Optional JSON report output path.")
    parser.add_argument("--limit", type=int, default=0, help="Evaluate only the first N rows (0 = all).")
    parser.add_argument("--save-all", action="store_true", help="Save all evaluated rows in report['examples'] instead of the first 10.",)
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--device", type=str, default="auto")
    args = parser.parse_args()

    device = select_device(args.device)
    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    tokenizer.no_padding()

    pad_id = tokenizer.token_to_id("<|pad|>")
    end_id = tokenizer.token_to_id("<|end|>")
    if pad_id is None:
        raise ValueError("Tokenizer is missing required <|pad|> token.")

    model, config = load_model_and_config(args.checkpoint, pad_token_id=pad_id, device=device)

    if args.export_config is not None:
        args.export_config.parent.mkdir(parents=True, exist_ok=True)
        payload = {"model_type": "tiny_gpt", **config.__dict__}
        args.export_config.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        print(f"Exported config to {args.export_config}")

    rows: list[dict] = []
    with args.test_file.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    if args.limit > 0:
        rows = rows[: args.limit]

    total = len(rows)
    exact_matches = 0
    base_cmd_matches = 0
    syntax_valid = 0
    examples: list[dict] = []

    norm_exact_matches = 0
    flag_f1_sum = 0.0
    token_f1_sum = 0.0

    for idx, row in enumerate(rows):
        nl, ref_cmd = parse_row(row)
        prompt_text = build_prompt(nl)
        input_ids = torch.tensor([tokenizer.encode(prompt_text).ids], dtype=torch.long, device=device)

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
        pred_cmd = extract_command(decoded, prompt_text)

        is_exact = pred_cmd == ref_cmd
        is_base = bool(ref_cmd) and (base_command(pred_cmd) == base_command(ref_cmd))
        is_syntax = check_bash_syntax(pred_cmd)

        pred_tokens = tokenize_cmd(pred_cmd)
        ref_tokens = tokenize_cmd(ref_cmd)

        is_norm_exact = normalize_cmd(pred_cmd) == normalize_cmd(ref_cmd)
        cur_flag_f1 = f1_score_sets(extract_flags(pred_tokens), extract_flags(ref_tokens))
        cur_token_f1 = token_f1(pred_tokens, ref_tokens)

        norm_exact_matches += int(is_norm_exact)
        flag_f1_sum += cur_flag_f1
        token_f1_sum += cur_token_f1

        exact_matches += int(is_exact)
        base_cmd_matches += int(is_base)
        syntax_valid += int(is_syntax)

        if args.save_all or idx < 10:
            examples.append(
                {
                    "nl": nl,
                    "ref_cmd": ref_cmd,
                    "pred_cmd": pred_cmd,
                    "exact_match": is_exact,
                    "base_cmd_match": is_base,
                    "syntax_valid": is_syntax,
                    "normalized_match": is_norm_exact,
                    "flag_f1": round(cur_flag_f1, 4),
                    "token_f1": round(cur_token_f1, 4),
                }
            )


    metrics = {
        "samples": total,
        "exact_match_rate": round(exact_matches / total, 4),
        "normalized_match_rate": round(norm_exact_matches / total, 4),
        "base_command_match_rate": round(base_cmd_matches / total, 4),
        "bash_syntax_valid_rate": round(syntax_valid / total, 4),
        "avg_flag_f1": round(flag_f1_sum / total, 4),
        "avg_token_f1": round(token_f1_sum / total, 4),
        "temperature": args.temperature,
        "max_new_tokens": args.max_new_tokens,
    }

    print(f"Samples               : {total}")
    print(f"Exact match           : {exact_matches}/{total} ({metrics['exact_match_rate']:.2%})")
    print(f"Base command match    : {base_cmd_matches}/{total} ({metrics['base_command_match_rate']:.2%})")
    print(f"Bash syntax valid (n) : {syntax_valid}/{total} ({metrics['bash_syntax_valid_rate']:.2%})")

    print(f"Normalized match      : {norm_exact_matches}/{total} ({norm_exact_matches / total:.2%})")
    print(f"Avg flag F1           : {flag_f1_sum / total:.4f}")
    print(f"Avg token F1          : {token_f1_sum / total:.4f}")

    if args.report_out is not None:
        args.report_out.parent.mkdir(parents=True, exist_ok=True)
        report = {"metrics": metrics, "examples": examples}
        args.report_out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"Saved report to {args.report_out}")


if __name__ == "__main__":
    main()

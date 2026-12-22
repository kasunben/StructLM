"""Train a byte-level BPE tokenizer for StructLM on prepared JSONL splits."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from tokenizers import Tokenizer
from tokenizers.decoders import ByteLevel as ByteLevelDecoder
from tokenizers.models import BPE
from tokenizers.pre_tokenizers import ByteLevel as ByteLevelPreTokenizer
from tokenizers.processors import TemplateProcessing
from tokenizers.trainers import BpeTrainer


SPECIAL_TOKENS = [
    "<|pad|>",
    "<|format|>",
    "<|input|>",
    "<|output|>",
    "<|end|>",
]


def iter_texts(jsonl_path: Path):
    """Stream the formatted prompt strings from a JSONL file."""
    with jsonl_path.open("r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            text = row.get("text")
            if text:
                yield text


def train_tokenizer(
    train_jsonl: Path,
    vocab_size: int,
    min_frequency: int,
) -> Tokenizer:
    """Build and train a ByteLevel BPE tokenizer with StructLM special tokens."""
    # No unknown token is needed: the full byte alphabet below can encode any text.
    tokenizer = Tokenizer(BPE())
    tokenizer.pre_tokenizer = ByteLevelPreTokenizer(add_prefix_space=False)
    tokenizer.decoder = ByteLevelDecoder()

    trainer = BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=min_frequency,
        special_tokens=SPECIAL_TOKENS,
        initial_alphabet=ByteLevelPreTokenizer.alphabet(),
        show_progress=True,
    )

    tokenizer.train_from_iterator(iter_texts(train_jsonl), trainer=trainer)

    # Keep special tokens intact during encoding/decoding.
    tokenizer.add_special_tokens(SPECIAL_TOKENS)

    pad_id = tokenizer.token_to_id("<|pad|>")
    if pad_id is not None:
        tokenizer.enable_padding(pad_id=pad_id, pad_token="<|pad|>")

    tokenizer.post_processor = TemplateProcessing(
        single="$A",
        special_tokens=[(tok, tokenizer.token_to_id(tok)) for tok in SPECIAL_TOKENS],
    )
    return tokenizer


def main() -> None:
    parser = argparse.ArgumentParser(description="Train StructLM tokenizer.")
    parser.add_argument("--train-file", type=Path, default=Path("data/train.jsonl"))
    parser.add_argument("--vocab-size", type=int, default=4096)
    parser.add_argument("--min-frequency", type=int, default=2)
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("tokenizer/structlm_tokenizer.json"),
    )
    args = parser.parse_args()

    if not args.train_file.exists():
        raise FileNotFoundError(f"Missing training file: {args.train_file}")

    tokenizer = train_tokenizer(
        train_jsonl=args.train_file,
        vocab_size=args.vocab_size,
        min_frequency=args.min_frequency,
    )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    tokenizer.save(str(args.out))
    print(f"Saved tokenizer ({tokenizer.get_vocab_size()} tokens) -> {args.out}")


if __name__ == "__main__":
    main()

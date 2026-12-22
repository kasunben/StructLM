"""Prepare jiacheng-ye/nl2bash into StructLM's unified JSONL format."""

from __future__ import annotations

import argparse
import json
import random
import re
import shlex
from pathlib import Path
from typing import Any


# Candidate column names because dataset schemas can vary slightly across versions.
NL_COLUMNS = ("nl", "invocation", "description", "prompt", "text", "input", "english", "src")
CMD_COLUMNS = ("cmd", "bash", "command", "output", "target", "code", "tgt")


def pick_field(row: dict[str, Any], candidates: tuple[str, ...]) -> str | None:
    """Return the first non-empty string found among candidate column names."""
    for col in candidates:
        if col in row and row[col] is not None:
            value = row[col]
            if isinstance(value, (list, tuple)):
                value = " ".join(str(x).strip() for x in value if x is not None)
            text = str(value).strip()
            if text:
                return text
    return None


def normalize_whitespace(text: str) -> str:
    """Collapse repeated spaces/tabs while keeping single-line readability."""
    return " ".join(text.split())


def format_prompt(nl: str, cmd: str, fmt: str = "bash") -> str:
    """Wrap a pair in StructLM's format-agnostic special-token envelope."""
    return f"<|format|>{fmt}<|input|>{nl}<|output|>{cmd}<|end|>"


def collect_rows(dataset_name: str) -> list[dict[str, str]]:
    """Load all available splits, extract (nl, bash) pairs, and deduplicate."""
    from datasets import load_dataset  # Imported here so the split helpers work without it.

    ds_dict = load_dataset(dataset_name, revision="refs/convert/parquet")
    first_split = next(iter(ds_dict.values()))
    print("Detected columns:", first_split.column_names)

    seen_keys: set[tuple[str, str]] = set()
    records: list[dict[str, str]] = []
    skipped_missing = 0
    skipped_dupes = 0

    for split_name, split_ds in ds_dict.items():
        for row in split_ds:
            nl_val = row.get("nl")
            cmd_val = row.get("bash")

            if nl_val is None or cmd_val is None:
                skipped_missing += 1
                continue

            nl = normalize_whitespace(str(nl_val))
            cmd = str(cmd_val).strip()
            if not nl or not cmd:
                skipped_missing += 1
                continue

            key = (nl, cmd)
            if key in seen_keys:
                skipped_dupes += 1
                continue
            seen_keys.add(key)

            records.append(
                {
                    "format": "bash",
                    "nl": nl,
                    "cmd": cmd,
                    "source_split": split_name,
                    "text": format_prompt(nl, cmd, fmt="bash"),
                }
            )

    print(f"Loaded {len(records)} unique pairs from '{dataset_name}'.")
    print(f"Skipped: {skipped_missing} missing/empty, {skipped_dupes} duplicates.")
    return records


def request_key(nl: str) -> str:
    """Request text ignoring case, punctuation, and spacing."""
    return " ".join(re.findall(r"\w+", nl.lower())) or nl


def command_key(cmd: str) -> str:
    """Command ignoring quoting, spacing, and short-flag order (as in normalized_match)."""
    try:
        tokens = shlex.split(cmd)
    except ValueError:
        tokens = cmd.split()
    return " ".join(
        "-" + "".join(sorted(tok[1:])) if re.fullmatch(r"-[A-Za-z]{2,}", tok) else tok
        for tok in tokens
    )


def group_records(records: list[dict[str, str]]) -> list[list[dict[str, str]]]:
    """Group rows linked, directly or through other rows, by a shared request or command."""
    parent = list(range(len(records)))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    first_seen: dict[tuple[str, str], int] = {}
    for i, row in enumerate(records):
        for key in (("nl", request_key(row["nl"])), ("cmd", command_key(row["cmd"]))):
            parent[find(i)] = find(first_seen.setdefault(key, i))

    groups: dict[int, list[dict[str, str]]] = {}
    for i, row in enumerate(records):
        groups.setdefault(find(i), []).append(row)
    return list(groups.values())


def split_grouped(
    records: list[dict[str, str]], val_size: int, test_size: int, rng: random.Random
) -> dict[str, list[dict[str, str]]]:
    """Split so that no request or command appears in more than one split."""
    groups = group_records(records)
    rng.shuffle(groups)
    targets = {"test": test_size, "val": val_size}
    splits: dict[str, list[dict[str, str]]] = {"train": [], "val": [], "test": []}
    for group in groups:
        for name, target in targets.items():
            if len(splits[name]) + len(group) <= target:
                splits[name].extend(group)
                break
        else:
            splits["train"].extend(group)
    for rows in splits.values():
        rng.shuffle(rows)

    for field, key_fn in (("nl", request_key), ("cmd", command_key)):
        keys = [{key_fn(row[field]) for row in rows} for rows in splits.values()]
        if keys[0] & keys[1] or keys[0] & keys[2] or keys[1] & keys[2]:
            raise RuntimeError(f"Grouped splits still share a '{field}' value.")
    print(f"Grouped {len(records)} rows into {len(groups)} linked groups; no overlap between splits.")
    return splits


def write_jsonl(path: Path, rows: list[dict[str, str]]) -> None:
    """Write one JSON object per line (JSONL)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare StructLM nl2bash data.")
    parser.add_argument("--dataset", default="jiacheng-ye/nl2bash")
    parser.add_argument("--out-dir", type=Path, default=Path("data"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--val-ratio", type=float, default=0.05)
    parser.add_argument("--test-ratio", type=float, default=0.05)
    parser.add_argument(
        "--split-mode",
        choices=("grouped", "random"),
        default="grouped",
        help="'grouped' keeps shared requests/commands in one split; 'random' reproduces v0.1.",
    )
    args = parser.parse_args()

    records = collect_rows(args.dataset)
    if not records:
        raise RuntimeError("No valid (nl, cmd) rows were extracted. Check dataset columns.")

    rng = random.Random(args.seed)
    rng.shuffle(records)

    total = len(records)
    val_size = max(1, int(total * args.val_ratio))
    test_size = max(1, int(total * args.test_ratio))
    train_size = total - val_size - test_size

    if args.split_mode == "grouped":
        splits = split_grouped(records, val_size, test_size, rng)
    else:
        splits = {
            "train": records[:train_size],
            "val": records[train_size : train_size + val_size],
            "test": records[train_size + val_size :],
        }

    for name, rows in splits.items():
        out_path = args.out_dir / f"{name}.jsonl"
        write_jsonl(out_path, rows)
        print(f"Wrote {len(rows):5d} rows -> {out_path}")


if __name__ == "__main__":
    main()

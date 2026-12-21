import argparse
import json
import subprocess
from collections import Counter
from pathlib import Path


def load_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def parse_row(row: dict) -> tuple[str, str]:
    nl = str(row.get("nl") or row.get("prompt") or row.get("invocation") or "").strip()
    cmd = str(row.get("cmd") or row.get("ref_cmd") or row.get("command") or "").strip()
    return nl, cmd


def check_syntax(cmd: str) -> bool:
    if not cmd:
        return False
    res = subprocess.run(["bash", "-n"], input=cmd, text=True, capture_output=True)
    return res.returncode == 0


def audit_split(name: str, rows: list[dict]) -> set[tuple[str, str]]:
    empty = 0
    invalid = 0
    pairs = []
    cmds = []

    for row in rows:
        nl, cmd = parse_row(row)
        if not nl or not cmd:
            empty += 1
            continue
        if not check_syntax(cmd):
            invalid += 1
        pairs.append((nl, cmd))
        cmds.append(cmd)

    pair_counts = Counter(pairs)
    dup_pairs = sum(c - 1 for c in pair_counts.values() if c > 1)
    cmd_counts = Counter(cmds)

    print(f"\n=== {name} ({len(rows)} rows) ===")
    print(f"Empty nl/cmd     : {empty}")
    print(f"Invalid bash -n  : {invalid}")
    print(f"Duplicate pairs  : {dup_pairs}")
    print(f"Top 5 commands   : {cmd_counts.most_common(5)}")
    return set(pairs)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", type=Path, default=Path("data"))
    args = p.parse_args()

    splits = {}
    for name in ("train", "val", "test"):
        path = args.data_dir / f"{name}.jsonl"
        if path.exists():
            splits[name] = audit_split(name, load_jsonl(path))

    if "train" in splits and "test" in splits:
        leak = len(splits["train"] & splits["test"])
        print(f"\nTrain/test exact pair overlap: {leak}")
    if "train" in splits and "val" in splits:
        leak = len(splits["train"] & splits["val"])
        print(f"Train/val exact pair overlap : {leak}")


if __name__ == "__main__":
    main()
import argparse
import csv
import json
import re
import shlex
from collections import Counter, defaultdict
from pathlib import Path


def load_records(path: Path) -> list[dict]:
    if path.suffix == ".jsonl":
        rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    elif path.suffix == ".csv":
        with path.open(newline="") as f:
            rows = list(csv.DictReader(f))
    else:
        data = json.loads(path.read_text())
        if isinstance(data, dict):
            for key in ("examples", "results", "predictions"):
                if isinstance(data.get(key), list):
                    rows = data[key]
                    break
            else:
                rows = [data]
        else:
            rows = data
    return [r for r in rows if isinstance(r, dict)]


def tokenize_cmd(cmd: str) -> list[str]:
    cmd = cmd.strip()
    try:
        return shlex.split(cmd)
    except ValueError:
        return cmd.split()


def base_cmd(tokens: list[str]) -> str:
    for tok in tokens:
        if "=" in tok and not tok.startswith("-"):
            continue
        return tok
    return ""


def normalize_cmd(cmd: str) -> str:
    tokens = tokenize_cmd(cmd)
    if not tokens:
        return ""
    # Light normalization for equivalence checks (collapse whitespace, sort short flags)
    norm = []
    for tok in tokens:
        if re.fullmatch(r"-[A-Za-z]{2,}", tok):
            norm.append("-" + "".join(sorted(tok[1:])))
        else:
            norm.append(tok)
    return " ".join(norm)


def extract_flags(tokens: list[str]) -> set[str]:
    return {t for t in tokens if t.startswith("-")}


def has_placeholder_or_path_mismatch(pred_toks: list[str], gold_toks: list[str]) -> bool:
    placeholder_re = re.compile(r"(<[^>]+>|\$\{?\w+\}?|\[[^\]]+\]|/path/to/|foo|bar)")
    pred_has = any(placeholder_re.search(t) for t in pred_toks)
    gold_has = any(placeholder_re.search(t) for t in gold_toks)
    if pred_has != gold_has:
        return True
    pred_paths = {t for t in pred_toks if "/" in t and not t.startswith("-")}
    gold_paths = {t for t in gold_toks if "/" in t and not t.startswith("-")}
    return bool(gold_paths) and pred_paths != gold_paths


def classify(pred: str, gold: str) -> str:
    pred_s, gold_s = pred.strip(), gold.strip()
    if pred_s == gold_s:
        return "exact_match"
    if normalize_cmd(pred_s) == normalize_cmd(gold_s):
        return "equivalent_formatting"

    p_toks, g_toks = tokenize_cmd(pred_s), tokenize_cmd(gold_s)
    p_base, g_base = base_cmd(p_toks), base_cmd(g_toks)

    if not p_toks or p_base != g_base:
        return "wrong_base_command"
    if extract_flags(p_toks) != extract_flags(g_toks):
        return "wrong_flags_or_options"
    if has_placeholder_or_path_mismatch(p_toks, g_toks):
        return "path_or_placeholder_mismatch"
    return "args_or_pipeline_diff"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--preds", required=True, type=Path, help="JSONL, CSV, or JSON eval predictions")
    parser.add_argument("--pred-key", default="pred_cmd")
    parser.add_argument("--gold-key", default="ref_cmd")
    parser.add_argument("--samples", type=int, default=5)
    args = parser.parse_args()

    rows = load_records(args.preds)
    for key in (args.pred_key, args.gold_key):
        missing = sum(key not in row for row in rows)
        if missing:
            parser.error(f"{missing}/{len(rows)} rows have no '{key}' field; check --pred-key/--gold-key.")
    counts = Counter()
    examples = defaultdict(list)

    for row in rows:
        pred = str(row.get(args.pred_key, ""))
        gold = str(row.get(args.gold_key, ""))
        bucket = classify(pred, gold)
        counts[bucket] += 1
        if bucket != "exact_match" and len(examples[bucket]) < args.samples:
            examples[bucket].append((pred, gold))

    total = len(rows)
    print(f"Total evaluated: {total}\n")
    print("| Bucket | Count | Share |")
    print("| --- | ---: | ---: |")
    for bucket, cnt in counts.most_common():
        pct = (cnt / total * 100) if total else 0.0
        print(f"| {bucket} | {cnt} | {pct:.2f}% |")

    for bucket, items in examples.items():
        print(f"\n### Samples: {bucket}")
        for pred, gold in items:
            print(f"- GOLD: `{gold}`\n  PRED: `{pred}`")


if __name__ == "__main__":
    main()

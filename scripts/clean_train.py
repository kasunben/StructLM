import argparse
import json
import re
import subprocess
from pathlib import Path

TRANSLATE_QUOTES = str.maketrans({
    "“": '"',
    "”": '"',
    "‘": "'",
    "’": "'",
})


def parse_row(row: dict) -> tuple[str, str]:
    nl = str(row.get("nl") or row.get("prompt") or row.get("invocation") or "").strip()
    cmd = str(row.get("cmd") or row.get("ref_cmd") or row.get("command") or "").strip()
    return nl, cmd


# Quoted strings and backslash escapes match first, so only bare parens are escaped.
QUOTED_ESCAPED_OR_PAREN = re.compile(r"""'[^']*'|"(?:\\.|[^"\\])*"|\\.|[()]""")


def escape_bare_parens(cmd: str) -> str:
    return QUOTED_ESCAPED_OR_PAREN.sub(
        lambda m: "\\" + m[0] if m[0] in ("(", ")") else m[0], cmd
    )


def repair_cmd(cmd: str) -> str:
    """Apply repairs one at a time, stopping as soon as the command parses."""
    cmd = cmd.translate(TRANSLATE_QUOTES)
    if is_valid_bash(cmd):
        return cmd
    # Replace Bash 4+ `|&` with POSIX/Bash-3.2 compatible `2>&1 |`
    cmd = re.sub(r"\|\s*&", "2>&1 |", cmd)
    if is_valid_bash(cmd):
        return cmd
    # Escape unescaped grouping parens in `find` commands
    if re.match(r"^\s*find\b", cmd):
        cmd = escape_bare_parens(cmd)
    return cmd


def replace_cmd_in_text(text: str, old: str, new: str) -> str:
    """Keep `text` in sync with the command: it is the field train.py reads."""
    old_tail = f"<|output|>{old}<|end|>"
    if not text.endswith(old_tail):
        raise ValueError(f"Row 'text' does not end with its command: {old!r}")
    return text[: -len(old_tail)] + f"<|output|>{new}<|end|>"


def is_valid_bash(cmd: str) -> bool:
    if not cmd:
        return False
    res = subprocess.run(["bash", "-n"], input=cmd, text=True, capture_output=True)
    return res.returncode == 0


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--input", type=Path, default=Path("data/train.jsonl"))
    p.add_argument("--output", type=Path, default=Path("data/train_clean.jsonl"))
    args = p.parse_args()

    kept = 0
    repaired = 0
    dropped = 0

    with args.input.open() as fin, args.output.open("w") as fout:
        for line in fin:
            if not line.strip():
                continue
            row = json.loads(line)
            nl, cmd = parse_row(row)
            if not nl or not cmd:
                dropped += 1
                continue

            if is_valid_bash(cmd):
                fout.write(json.dumps(row) + "\n")
                kept += 1
                continue

            fixed = repair_cmd(cmd)
            if is_valid_bash(fixed):
                # Update whichever command key the row uses
                for key in ("cmd", "ref_cmd", "command"):
                    if key in row:
                        row[key] = fixed
                        break
                else:
                    row["cmd"] = fixed
                if "text" in row:
                    row["text"] = replace_cmd_in_text(row["text"], cmd, fixed)
                fout.write(json.dumps(row) + "\n")
                kept += 1
                repaired += 1
            else:
                dropped += 1

    print(f"Kept: {kept} (repaired: {repaired}) | Dropped: {dropped} -> {args.output}")


if __name__ == "__main__":
    main()
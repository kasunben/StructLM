"""Tests for data preparation, cleaning, and error analysis (python -m unittest discover tests)."""

import contextlib
import importlib.util
import io
import json
import random
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from scripts import clean_train, error_analysis_v01
from scripts.prepare_data import command_key, format_prompt, request_key, split_grouped


def make_row(nl: str, cmd: str) -> dict[str, str]:
    return {"nl": nl, "cmd": cmd, "text": format_prompt(nl, cmd)}


def run_main(module, *args: str) -> str:
    out = io.StringIO()
    with mock.patch("sys.argv", ["prog", *args]), contextlib.redirect_stdout(out):
        module.main()
    return out.getvalue()


class CleanTrainTests(unittest.TestCase):
    def test_repairs_reach_the_text_field(self):
        rows = [
            make_row("search", 'grep -r "some text” dir'),
            make_row("print", "find . ( -name a -o -name b ) -print"),
            make_row("list", "ls -l"),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            src, dst = Path(tmp, "in.jsonl"), Path(tmp, "out.jsonl")
            src.write_text("".join(json.dumps(r) + "\n" for r in rows))
            run_main(clean_train, "--input", str(src), "--output", str(dst))
            cleaned = [json.loads(line) for line in dst.read_text().splitlines()]

        self.assertEqual(
            [r["cmd"] for r in cleaned],
            ['grep -r "some text" dir', r"find . \( -name a -o -name b \) -print", "ls -l"],
        )
        for row in cleaned:
            self.assertEqual(row["text"], format_prompt(row["nl"], row["cmd"]))

    def test_quoted_and_escaped_parens_are_kept(self):
        self.assertEqual(
            clean_train.escape_bare_parens(r"""find ( -name 'a(' -o -name "b)" \) )"""),
            r"""find \( -name 'a(' -o -name "b)" \) \)""",
        )
        self.assertEqual(
            clean_train.repair_cmd(r"find -iname “*.c” -exec grep -l ‘main(‘ {} \;"),
            r"""find -iname "*.c" -exec grep -l 'main(' {} \;""",
        )

    def test_out_of_sync_text_is_rejected(self):
        with self.assertRaises(ValueError):
            clean_train.replace_cmd_in_text(format_prompt("list", "ls -a"), "ls", "ls -l")


class GroupedSplitTests(unittest.TestCase):
    def test_no_request_or_command_is_shared(self):
        rng = random.Random(0)
        rows = [make_row(f"Request {rng.randrange(150)}!", f"cmd{rng.randrange(150)} -x") for _ in range(200)]
        rows += [make_row(f"unique {i}", f"only{i}") for i in range(300)]
        with contextlib.redirect_stdout(io.StringIO()):
            splits = split_grouped(rows, val_size=50, test_size=50, rng=random.Random(1))

        self.assertEqual({k: len(v) for k, v in splits.items()}, {"train": 400, "val": 50, "test": 50})
        for field, key in (("nl", request_key), ("cmd", command_key)):
            seen = [{key(r[field]) for r in part} for part in splits.values()]
            self.assertEqual(len(set.union(*seen)), sum(map(len, seen)))

    def test_keys_ignore_formatting(self):
        self.assertEqual(request_key("List  all files."), request_key("list all files"))
        self.assertEqual(command_key("ls -la 'dir'"), command_key('ls  -al "dir"'))
        self.assertNotEqual(command_key("ls -l"), command_key("ls -a"))


@unittest.skipUnless(importlib.util.find_spec("tokenizers"), "tokenizers is not installed")
class TokenizerTests(unittest.TestCase):
    def test_characters_missing_from_training_survive(self):
        from scripts.train_tokenizer import train_tokenizer

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp, "train.jsonl")
            path.write_text(json.dumps(make_row("list files", "ls -l")) + "\n")
            tokenizer = train_tokenizer(path, vocab_size=300, min_frequency=1)

        text = format_prompt("find 日本 é 🎉", "grep '日本' é")
        ids = tokenizer.encode(text).ids
        self.assertNotIn(tokenizer.token_to_id("<|pad|>"), ids)
        self.assertEqual(tokenizer.decode(ids, skip_special_tokens=False), text)


class ErrorAnalysisTests(unittest.TestCase):
    def analyze(self, rows: list[dict], *args: str) -> str:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp, "report.json")
            path.write_text(json.dumps({"examples": rows}))
            return run_main(error_analysis_v01, "--preds", str(path), *args)

    def test_defaults_read_evaluate_reports(self):
        out = self.analyze([{"ref_cmd": "ls -l", "pred_cmd": "ls -l"}, {"ref_cmd": "ls", "pred_cmd": "pwd"}])
        self.assertIn("| exact_match | 1 | 50.00% |", out)
        self.assertIn("| wrong_base_command | 1 | 50.00% |", out)

    def test_missing_keys_are_an_error(self):
        with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
            self.analyze([{"ref_cmd": "ls", "pred_cmd": "ls"}], "--pred-key", "pred")


if __name__ == "__main__":
    unittest.main()

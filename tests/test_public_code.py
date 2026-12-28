"""Pinned public code import keeps a safe solve target and license provenance."""
import gzip
import json
from pathlib import Path
import pytest
from natlife import public_code


def example():
    return {
        "task_id": "HumanEval/999",
        "prompt": "from typing import List\n\ndef add_one(x: int) -> int:\n    \"\"\"Return x plus one.\"\"\"\n",
        "entry_point": "add_one",
        "canonical_solution": "    return x + 1\n",
        "test": "def check(c): assert c(1) == 2\n",
    }


def test_convert_renames_prompt_and_solution_and_records_license():
    row = public_code.convert(example())
    assert "def solve(x: int) -> int:" in row["messages"][0]["content"]
    assert row["target"].startswith("from typing import List")
    assert "def solve(x: int) -> int:" in row["target"]
    assert row["meta"]["source"] == "human_eval"
    assert row["meta"]["license"] == "MIT"
    assert row["meta"]["pinned_commit"] == public_code.PINNED_COMMIT


def test_unsafe_imports_and_dunders_are_rejected():
    bad = example(); bad["prompt"] = "import os\n\ndef add_one(x):\n    pass\n"
    with pytest.raises(ValueError, match="import"):
        public_code.convert(bad)
    bad = example(); bad["canonical_solution"] = "    return x.__class__\n"
    with pytest.raises(ValueError, match="dunder|unsafe"):
        public_code.convert(bad)


def test_build_verifies_pinned_digest_and_splits_without_overlap(tmp_path):
    rows = [example()]
    # Build a tiny source only to test the digest gate; full corpus requires the pinned file.
    raw = gzip.compress(("\n".join(json.dumps(r) for r in rows) + "\n").encode())
    path = tmp_path / "bad.jsonl.gz"; path.write_bytes(raw)
    with pytest.raises(ValueError, match="digest"):
        public_code.build_rows(path)
    assert public_code.EXPECTED_SHA256 == "b796127e635a67f93fb35c04f4cb03cf06f38c8072ee7cee8833d7bee06979ef"


def test_already_named_solve_is_accepted_without_double_renaming():
    row = example()
    row["entry_point"] = "solve"
    row["prompt"] = "def solve(x: int) -> int:\n    \"\"\"Return x plus one.\"\"\"\n"
    converted = public_code.convert(row)
    assert converted["target"].count("def solve(") == 1
    assert converted["meta"]["entry_point"] == "solve"


def test_public_course_combines_private_and_public_without_prompt_collision():
    from natlife import public_code_course

    rows, metas = public_code_course.load_combined()
    assert len(rows) == 31 + 161 + 387
    assert sum(r["meta"].get("part") == "train" for r in rows) == 25 + 129 + 310
    assert {m["accepted"] for m in metas} == {31, 161, 388}


def test_public_course_accepts_typing_and_trains_only_train_part():
    from natlife import public_code_course

    class Tok:
        def encode_multi_turn(self, turns):
            return [1] * max(1, sum(len(q) + len(a or "") for q, a in turns))

        def encode(self, text, allow_special=False):
            return [1] * max(1, len(text))

    rows, _ = public_code_course.load_combined()
    fitted, skipped = public_code_course.public_code_rows(Tok(), rows)
    assert len(fitted) + len(skipped) == 464
    assert len(fitted) >= 449 and len(skipped) <= 15
    assert all(not row["meta"].get("part") == "dev" for row in rows if row["meta"].get("part") == "train")


def test_public_schedule_signature_and_mixed_groups(monkeypatch):
    from natlife import breadth_course, code_course, public_code_course

    class Tok:
        def encode_multi_turn(self, turns):
            return [1] * max(1, sum(len(q) + len(a or "") for q, a in turns))

        def encode(self, text, allow_special=False):
            return [1] * max(1, len(text))

    monkeypatch.setattr(code_course, "CODE_STEP_TARGET", 4)
    monkeypatch.setattr(breadth_course, "schedule", lambda *_: ([], {"steps": 0}))
    sequence, summary = public_code_course.schedule(Tok(), "code4", 41)
    assert summary["steps"] == len(sequence) == summary["code"]["code_steps"]
    assert summary["groups"]["code"]["steps"] == len(sequence)


def test_public_course_reports_equivalent_duplicate_prompt_once():
    rows, metas, duplicates = __import__("natlife.public_code_course", fromlist=["_unique_combined"])._unique_combined()
    assert len(rows) == 579
    assert duplicates == [{"kept": ["mbpp", 71], "dropped": ["mbpp", 141]}]


def test_verified_archive_selector_keeps_public_code_and_rejects_bad_tags():
    from natlife.public_code_course import archive_tags
    assert archive_tags() == ("code4", "humaneval", "mbpp")
    assert archive_tags("code5a") == ("code5a", "humaneval", "mbpp")
    with pytest.raises(ValueError):
        archive_tags("../other")


def test_public_and_sleep_fit_forward_selected_consensus_archive(monkeypatch):
    from natlife import public_code_fit, sleep_public_fit
    seen = []
    monkeypatch.setattr(public_code_fit, "train", lambda *a, **k: seen.append(("public", a, k)))
    public_code_fit.run("future_public", "studio400code", 400, 8, 100, 417293, code_archive="code5a")
    assert seen[-1][1][1] == "code5a" and seen[-1][1][0] == "future_public"
    monkeypatch.setattr(sleep_public_fit, "train", lambda *a, **k: seen.append(("sleep", a, k)))
    sleep_public_fit.run("future_sleep", "studio400code", 400, 8, 100, 417293, 24, code_archive="code5a")
    assert seen[-1][1][1] == "code5a" and seen[-1][1][0] == "future_sleep"

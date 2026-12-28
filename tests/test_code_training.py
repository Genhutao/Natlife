"""Splits, safety, and replay mixing for consensus-verified code data."""

import json
from pathlib import Path

import pytest

from natlife import code_archive, code_course


def make_snapshot(path, count=20, offset=0):
    rows = []
    for i in range(offset, offset + count):
        signature = "def solve(nums):"
        question = (
            f"第{i}道独立练习。给定整数列表 nums，返回元素个数。输入可以为空，"
            f"元素可以重复，不得修改原列表。请使用签名 {signature}，不要读写文件或访问网络，"
            f"返回值只能是整数并且结果唯一。"
        )
        solution = (
            "def solve(nums):\n"
            f"    value = len(nums) + {i}\n"
            "    # Keep the helper body long enough for static source validation.\n"
            "    return value if value >= 0 else -1"
        )
        rows.append({"serial": 100 + i, "family": "数组与双指针", "seed": 27138,
                     "problem_uid": f"problem-{i}", "question": question, "signature": signature,
                     "solution": solution, "covered_cases": 24})
    path.write_text(json.dumps({"report": {"protocol": "test"}, "rows": rows}, ensure_ascii=False), encoding="utf8")
    return rows


def test_export_requires_twenty_rows_and_uses_hash_split(tmp_path):
    snapshot = tmp_path / "verified.json"
    make_snapshot(snapshot, 19)
    with pytest.raises(ValueError, match="need at least 20"):
        code_archive.build_rows(snapshot, protected=[])

    make_snapshot(snapshot, 20)
    rows, report = code_archive.build_rows(snapshot, protected=[])
    assert report["accepted"] == 20 and report["train"] == 16 and report["dev"] == 4
    assert len({row["meta"]["serial"] for row in rows}) == 20
    assert all("tests" not in json.dumps(row, ensure_ascii=False) for row in rows)
    assert all(row["messages"][0]["content"].startswith(code_archive.PREFIX) for row in rows)


def test_protected_target_overlap_is_rejected(tmp_path):
    task = "给定整数数组 a 求元素和至少为 k 的最短连续子数组。要求 O(n)"
    assert code_archive.overlaps_target("请实现：" + task + "，签名 def solve(a, k):", [task])
    assert not code_archive.overlaps_target("统计一棵树的直径，签名 def solve(edges):", [task])


def test_code_course_excludes_dev_and_repeats_train_batches(tmp_path, monkeypatch):
    snapshot = tmp_path / "verified.json"
    make_snapshot(snapshot, 20)
    source_rows, _ = code_archive.build_rows(snapshot, protected=[])
    dataset = tmp_path / "code_training_demo.jsonl"
    dataset.write_text("\n".join(code_archive.canonical(row) for row in source_rows) + "\n", encoding="utf8")
    report = tmp_path / "code_training_demo.json"
    report.write_text(json.dumps({
        "accepted": 20,
        "train": 16,
        "dataset_sha256": code_archive.sha("\n".join(code_archive.canonical(row) for row in source_rows)),
    }), encoding="utf8")
    monkeypatch.setattr(code_course, "STORE", tmp_path)
    monkeypatch.setattr(code_course, "RESULTS", tmp_path)
    rows, meta = code_course.load_training("demo")
    assert meta["train"] == 16 and sum(row["meta"]["part"] == "dev" for row in rows) == 4

    class Tok:
        def encode_multi_turn(self, turns):
            return [1] * max(1, sum(len(q) + len(a or "") for q, a in turns))

        def encode(self, text, allow_special=False):
            return [1] * max(1, len(text))

    batches, info = code_course.code_batches(Tok(), rows, 41, repeat=2)
    assert info["rows"] == 16 and info["batches"] > 0
    assert len(batches) == info["batches"] * 2
    assert all(batch.kind == code_course.CODE_KIND for batch in batches)

    from natlife import breadth_course
    monkeypatch.setattr(breadth_course, "schedule", lambda tok, tag, seed: ([], {"archive": tag, "steps": 0}))
    sequence, summary = code_course.schedule(Tok(), "demo", 41)
    expected = summary["code"]["batches"] * summary["code"]["repeat"]
    assert len(sequence) == expected and summary["replay"]["steps"] == 0
    assert summary["groups"][code_course.CODE_KIND]["steps"] == expected


def test_code_eval_extracts_only_complete_solve_function():
    from natlife.code_eval import extract_code

    code, status = extract_code("```python\ndef solve(x):\n    return x\n```")
    assert status == "requires_judge" and code.startswith("def solve")
    assert extract_code("def other(x):\n    return x")[1] == "missing"
    assert extract_code("def solve(:\n    pass")[1] == "syntax"


def test_export_can_combine_separately_verified_batches(tmp_path):
    first, second = tmp_path / "a.json", tmp_path / "b.json"
    make_snapshot(first, 10, offset=0)
    make_snapshot(second, 10, offset=10)
    rows, report = code_archive.build_rows([first, second], protected=[])
    assert report["accepted"] == 20 and len(report["snapshots"]) == 2
    assert len({row["meta"]["problem_uid"] for row in rows}) == 20


def test_code_eval_report_tag_is_separate_from_heldout_dataset():
    from natlife.code_eval import report_path

    assert report_path("code4").name == "code_eval_code4.json"
    assert report_path("code4", "code4_base304").name == "code_eval_code4_base304.json"
    assert report_path("code4", "studio400code") != report_path("code4", "code4_base304")

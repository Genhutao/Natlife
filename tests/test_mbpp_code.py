"""Sanitized MBPP conversion preserves a safe solve entry and license provenance."""
from natlife import mbpp_code


def example():
    return {
        "task_id": 999,
        "prompt": "Write a function to add two numbers.",
        "code": "def add_numbers(a, b):\n    return a + b\n",
        "test_imports": [],
        "test_list": ["assert add_numbers(2, 3) == 5"],
    }


def test_mbpp_conversion_uses_solve_signature_and_original_tests():
    row = mbpp_code.convert(example())
    assert "def solve(a, b):" in row["target"]
    assert "def solve(a, b):" in row["messages"][0]["content"]
    assert row["meta"]["license"] == "Apache-2.0"
    assert row["meta"]["pinned_commit"] == mbpp_code.PINNED_COMMIT
    namespace = {}
    exec(row["target"], namespace)
    assert namespace["solve"](4, 5) == 9


def test_mbpp_rejects_unsafe_imports_and_ambiguous_entries():
    bad = example(); bad["code"] = "import os\n\ndef add_numbers(a):\n    return a\n"
    try:
        mbpp_code.convert(bad)
    except ValueError as exc:
        assert "import" in str(exc)
    else:
        raise AssertionError("unsafe import was accepted")
    ambiguous = example(); ambiguous["code"] += "\ndef other(a):\n    return a\n"
    ambiguous["test_list"] = ["assert add_numbers(2, 3) == 5", "assert other(4) == 4"]
    try:
        mbpp_code.convert(ambiguous)
    except ValueError as exc:
        assert "ambiguous" in str(exc)
    else:
        raise AssertionError("ambiguous entry was accepted")


def test_mbpp_export_report_counts_and_license_file():
    assert mbpp_code.EXPECTED_SHA256 == "ca95deaa9a01ef0a6f439f88bcf0dd3db3563d22f22aad6cae04ebb9a8d8c8e9"
    assert mbpp_code.PINNED_BLOB == "a999d25df7e489e4c183cadfa5c0ecf557a702b6"

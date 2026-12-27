"""Small checks for the optional trained program-sketch conversation expert."""
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from natlife.deliberation import describe
from natlife.program_sketch_session import Programming

ROOT = Path(__file__).resolve().parents[1] / "natlife" / "adapters"


@pytest.fixture(scope="module")
def program():
    needed = ("n1_program_sketch_factors", "n1_word_sharing_commit")
    if not all((ROOT / (name + ".pt")).exists() for name in needed):
        pytest.skip("optional local program checkpoints required")
    torch.set_num_threads(1)
    return Programming.load()


def test_cpp_hello_world_and_followups(program):
    reply, state = program.step("写个简单的C++的hellow world代码")
    assert reply and "int main()" in reply.text and "Hello, World!" in reply.text
    assert reply.report["act"] == "write" and reply.report["language"] == "cpp"
    assert not reply.report["executed"] and not reply.report["verified"]
    assert state == ("cpp", "hello", "one", "current")

    reply, state = program.step("那换成 Python 呢", state)
    assert reply and reply.text == 'print("Hello, World!")'
    assert state == ("python", "hello", "one", "current")

    reply, state = program.step("改成输出三遍", state)
    assert reply and "range(3)" in reply.text
    assert state == ("python", "hello", "three", "current")

    reply, state = program.step("刚才那个是什么编程语言", state)
    assert reply and "Python" in reply.text and reply.report["act"] == "identify"

    reply, state = program.step("你真运行过这段代码吗", state)
    assert reply and "没有" in reply.text and reply.report["act"] == "untested"


def test_unsupported_complex_program_is_not_claimed(program):
    reply, state = program.step("写个Python快速排序")
    assert reply and reply.report["act"] == "limited" and "不能" in reply.text


def test_unrelated_turn_moves_code_into_earlier_slot(program):
    _, state = program.step("用Python写个helloworld")
    reply, state = program.step("今天天气不错", state)
    assert reply is None and state == ("python", "hello", "one", "earlier")


def test_program_deliberation_is_explicitly_unverified(program):
    reply, _ = program.step("用Python写个helloworld")
    data = describe(
        None, SimpleNamespace(turn=1),
        "用Python写个helloworld", "2026-12-28",
        {"style": "program", "text": reply.text, "sources": [1],
         "operation": reply.report, "signal": "other", "role": "none"},
    )
    assert "尚未运行验证" in data["summary"]
    assert any("没有执行或编译" in x for x in data["checks"])

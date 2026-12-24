"""Edit the expression tree's surface, never a remembered numerical answer."""

from fractions import Fraction as F

import pytest
import torch

from natlife.expression_edit import Editor, bind, revise
from natlife.request_program import Incomplete, compile_atoms


@pytest.fixture(scope="module")
def editor():
    threads = torch.get_num_threads()
    torch.set_num_threads(min(threads, 2))
    try:
        yield Editor.load()
    finally:
        torch.set_num_threads(threads)


@pytest.fixture
def source():
    return compile_atoms((F(84), "times", F(7)))


@pytest.mark.parametrize(
    "text, expression, act, stance",
    [
        ("那改成除以十二呢？", "84÷12", "revise", "inherit"),
        ("把乘号换成减号", "84−7", "revise", "inherit"),
        ("接着除以十二", "588÷12", "carry", "plain"),
        ("把七改成九", "84×9", "revise", "inherit"),
        ("先不算，换成加上四", "84+4", "revise", "no_result"),
        ("改成乘以十一，先说题意", "84×11", "revise", "describe"),
        ("换成除以6，算不算随你", "84÷6", "revise", "permission"),
        ("换成除以六，这次认真算", "84÷6", "revise", "plain"),
    ],
)
def test_counterfactual_versus_carry(editor, source, text, expression, act, stance):
    edit = editor.read(text, source, F(588))
    assert edit and not edit.fail
    assert (edit.program.display(), edit.action, edit.attitude) == (expression, act, stance)
    assert source.display() == "84×7"


def test_missing_result_can_only_supply_an_expression(editor, source):
    assert editor.read("改成减去9", source).program.display() == "84−9"
    pending = editor.read("接着减去9", source)
    assert pending.fail == "unresolved" and pending.program is None
    assert editor.read("接着减去9", source, F(0)).program.display() == "0−9"
    assert editor.read("改成减去9", None) is None


@pytest.mark.parametrize("text", [
    "改成小青", "名字换成小夏", "改成五点半", "改成三个人", "再加两个人",
    "把八点改成九点", "把五人改成三人", "改成乘地铁", "再来一次",
    "她说改成除以九", "复述这句话，改成除以九", "别把乘改成除",
    "刚刚我让你做什么", "先说题意", "上一题是乘法还是加法", "换个话题，81÷3",
])
def test_unrelated_turns_do_not_capture_a_previous_problem(editor, source, text):
    assert editor.read(text, source, F(588)) is None


def test_ambiguity_and_contradictory_reference(editor, source):
    for text in ("把减号换成乘号", "换成九"):
        edit = editor.read(text, source)
        assert edit and edit.fail == "clarify" and edit.program is None
    repeated = compile_atoms((F(4), "times", F(4), "times", F(5)))
    with pytest.raises(Incomplete):
        revise(repeated, (F(4),), (F(12),))
    with pytest.raises(Incomplete):
        revise(repeated, (), ("split", F(8)))
    assert revise(repeated, ("times", F(5)), ("split", F(8))).display() == "4×4÷8"


def test_rebuilds_precedence_from_concepts():
    prior = compile_atoms((F(3), "plus", F(7), "times", F(9)))
    updated = bind("revise", prior, F(66), ("times",), ("minus",))
    assert updated.code == (F(3), F(7), "plus", F(9), "minus")
    assert prior.code == (F(3), F(7), F(9), "times", "plus")

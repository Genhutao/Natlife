import pytest
import torch
from torch import nn
from torch.nn import functional as F

from natlife.choice_lesson import FAMILIES, feasible, pair
from natlife.choice_train import group_pairs
from natlife.continual import answer_loss


def test_whole_pairs():
    seen = set()
    for i in range(1464):
        a, b = pair(i, 241297)
        seen.add(a.family)
        assert a.family == b.family
        assert a.turns[0][0] != b.turns[0][0]
        assert len(a.turns) == len(b.turns) == len(a.signatures) == len(b.signatures)
        for j, (x, y) in enumerate(zip(a.signatures, b.signatures, strict=True)):
            assert bool(x) == bool(y)
            if x:
                assert x != y and x in a.turns[j][1] and y in b.turns[j][1]
                assert a.turns[j][1] != b.turns[j][1]
    assert seen == set(FAMILIES)


def test_resource_preconditions():
    needs = (("纸", "笔"), ("纸", "章"), ("屏幕",))
    assert feasible(needs, {"墨水"}) == (0, 1, 2)
    assert feasible(needs, {"笔", "屏幕"}) == (1,)
    assert feasible(needs, {"纸"}) == (2,)
    assert not feasible(needs, {"纸", "屏幕"})


def test_pairing_requires_real_intervention():
    rows = [dict(meta=dict(contrast="a", side=i)) for i in (1, 0)]
    enc = [([2], [3]), ([4], [5])]
    assert group_pairs(rows + [dict(meta={})], enc + [([1], [7])]) == ([(enc[1], enc[0])], [([1], [7])])
    with pytest.raises(ValueError, match="incomplete"):
        group_pairs(rows[:1], enc[:1])
    with pytest.raises(ValueError, match="indistinguishable"):
        group_pairs(rows, [enc[0]] * 2)


class Tiny(nn.Module):
    def __init__(self):
        super().__init__()
        self.lm_head = nn.Identity()
        self.data = nn.Parameter(torch.arange(100).reshape(2, 5, 10).float() / 37)

    def forward(self, ids, **kwargs):
        return dict(logits=self.lm_head(self.data[:, : ids.shape[1]]))


def test_next_different_token_does_not_see_answer_suffix():
    m = Tiny()
    batch = [([1, 2], [4, 6, 2]), ([3, 1, 2], [4, 7, 8, 2])]
    # Row 1 needs six positions in this example.
    m.data = nn.Parameter(torch.arange(120).reshape(2, 6, 10).float() / 37)
    gap = answer_loss(m, batch, 0, contrast=0.5) - answer_loss(m, batch, 0)
    a, b = m.data[0, 2], m.data[1, 3]
    expected = 0.25 * (F.softplus(0.5 + a[7] - a[6]) + F.softplus(0.5 + b[6] - b[7]))
    torch.testing.assert_close(gap, expected)
    gap.backward()
    assert m.data.grad.count_nonzero() == 4
    assert m.data.grad[0, 2, 6] < 0 and m.data.grad[1, 3, 7] < 0
    with pytest.raises(ValueError, match="different targets"):
        answer_loss(m, [batch[0]] * 2, 0, contrast=0.2)
    assert not m.lm_head._forward_pre_hooks


def test_closed_loop_counts_changed_history_and_unstable_outputs():
    from natlife.choice_probe import compare, pairs

    def branch(side, name):
        first = dict(role="user", content=name + "拿走了车票。")
        answer = dict(role="assistant", content="好。")
        question = dict(role="user", content="是谁？")
        common = dict(scene="story", source="trajectory", side=side)
        return [
            dict(meta=dict(**common, step=0, contrast=""), target="好。", messages=[first]),
            dict(
                meta=dict(**common, step=1, contrast="story/1"),
                target=name,
                messages=[first, answer, question],
            ),
        ]

    a, b = branch(0, "卫宁"), branch(1, "周月")
    (twin,) = list(pairs([b[1], a[0], b[0], a[1]]))
    correct = compare(twin, [["好", "卫宁"], ["好", "周月"]])
    assert correct["complete"] == correct["exact_history"] == correct["stable_both"] == 1
    identical = compare(twin, [["好", "卫宁"], ["好", "卫宁"]])
    assert identical["ignored_history"] == 1 and identical["complete"] == 0
    reverse = compare(twin, [["好", "周月"], ["好", "卫宁"]])
    assert reverse["swapped"] == 1 and reverse["exact_both"] == 0
    with pytest.raises(ValueError, match="sibling"):
        list(pairs(a))

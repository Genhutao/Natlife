from datetime import date
from types import SimpleNamespace

import torch
from torch.nn import functional as F

from natlife.affective_memory import FEELINGS, N
from natlife.affective_temporal import Difference, Trace
from natlife.social_subject import Focus, SelfView, context, describe_view
from natlife.social_subject_model import ACTS, OWNERS, RESPONSES, TOPICS


class Dummy:
    def __init__(self, act, owner, response, topic, wants_ref=False):
        self.items = (act, owner, response, topic, wants_ref)

    def __call__(self, ids, features):
        assert features.ndim == 2 and ids.ndim == 2
        return tuple(
            F.one_hot(torch.tensor([group.index(value)]), len(group)).float() * 25
            for group, value in zip(
                (ACTS, OWNERS, RESPONSES, TOPICS, (False, True)), self.items, strict=True
            )
        )


def test_focus_needs_the_last_delivered_turn_on_the_same_day():
    past = Focus("appetite", 9, 7)
    assert context(past, 7, 10) == ("appetite", "engage")
    assert context(past, 7, 11) == context(past, 8, 10) == ("blank", "plain")
    assert context(Focus("repair", 9, 7), 7, 10) == ("repair", "reflect")
    v = SelfView(Dummy("why", "dialogue", "meal_detail", "repair", True), None, None)
    item = v.observe("我刚才没有听清楚", past, None, 10, 7)
    assert item.sources == (9,) and item.metrics()["request"] == "why"
    assert v.observe("能再说一次吗", past, None, 10, 7, without="focus") is None
    assert v.observe("听不懂", past, None, 10, 8) is None
    assert v.observe("听不懂", past, None, 11, 7) is None
    before = SimpleNamespace(last_exchange=past, affect_trace=None, system=SimpleNamespace(self_view=v))
    checks = []
    description = describe_view(
        before, SimpleNamespace(turn=10), "听不懂", date.fromordinal(7), item.metrics(), checks
    )
    assert "追问" in description and len(checks) == 1


def test_user_report_survives_a_question_but_withdraws_when_outdated():
    origin = torch.zeros(1, 2 * N + 3)
    origin[0, FEELINGS.index("relieved")] = 1
    old = Trace(
        origin, ((3,), (), ()), (3, 0, 0), 7, 3, (Difference("nervous", "relieved", (1, 3), 3), None)
    )
    affect = SimpleNamespace(base=SimpleNamespace(words=None), voice=None)
    v = SelfView(Dummy("current", "user", "to_user", "other"), None, affect)
    d = v.observe("我的感受", None, old, 4, 7)
    assert d.sources == (3,) and d.prior == "relieved" and d.temporal
    assert v.observe("我的感受", None, old, 4, 7, without="memory") is None
    assert v.observe("我的感受", None, old, 9, 7) is None
    assert v.observe("我的感受", None, old, 4, 8) is None
    v.model = Dummy("difference", "dialogue", "change", "other")
    d = v.observe("比较", None, old, 5, 7)
    assert d.sources == (1, 3) and d.prior == "nervous" and d.current == "relieved"
    assert v.observe("比较", None, old, 7, 7) is None
    assert v.observe("比较", None, None, 5, 7) is None
    assert torch.count_nonzero(old.rows) == 1


def test_new_assistant_topic_does_not_borrow_user_evidence():
    v = SelfView(Dummy("appetite", "assistant", "appetite", "appetite"), None, None)
    d = v.observe("想不想喝点汤", Focus("mood", 2, 1), None, 3, 1)
    assert not d.sources and d.owner == "assistant" and d.topic == "appetite"
    assert v.observe("喝" * 95, None, None, 3, 1) is None
    v.model = Dummy("pass", "other", "pass", "other")
    assert v.observe("她也要尝尝吗", None, None, 3, 1) is None

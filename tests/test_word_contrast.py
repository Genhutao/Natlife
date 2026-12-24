"""The retained clause is a learned signal, never a command queue."""

from types import SimpleNamespace

import torch

from natlife.joint_session import Notion
from natlife.role_goal_plan import vector
from natlife.word_contrast import CONTEXT, WORDS, Bound, Reading, inputs
from natlife.word_gesture_session import Interaction, active, observed, propose


def stub(move, source):
    c = SimpleNamespace(active_role="cat", turn=3, live_flow=None, _origin=lambda k: 1)
    c.system = SimpleNamespace(
        gesture=SimpleNamespace(
            net=SimpleNamespace(link=lambda t, k: move),
            voice=SimpleNamespace(schema=WORDS, spell=lambda x: x[0]),
        )
    )
    rows = [
        Notion(2, 1, "cat", "talk", interaction=source),
        Notion(3, 2, "cat", "talk", interaction=Interaction("none", "none", "stop", 3)),
    ]
    return c, rows


def test_listen_does_not_invent_contact():
    c, rows = stub(
        Reading("listen", "none", "none", 1.0, (2, 2, 0, 1, 1)), Interaction("hug", "actor", "act", 2)
    )
    r = propose(c, "句子和上下", rows, 0, 3)
    assert r.report()["retained_span"] == [3, 5]
    assert r.sources == (1, 4)
    assert r.text == "listen" and r.report()["performed"] is False
    assert "affect_state" not in r.report()
    rows.append(Notion(4, 3, "cat", "talk", interaction=observed(r.report())))
    assert active(rows, 5, 4, 0) is None


def test_return_to_a_topic_is_not_the_last_event():
    c, rows = stub(
        Reading("refocus", "hug", "none", 1.0, (1, 2, 1)), Interaction("hug", "user", "act", 2)
    )
    r = propose(c, "回话题", rows, 0, 3)
    assert r.sources == (1, 2, 4) and r.text == "recall_hug_user"
    assert not r.report().get("retained_span")
    rows.append(Notion(4, 3, "cat", "talk", interaction=observed(r.report())))
    assert active(rows, 5, 4, 0) is None
    assert propose(c, "回话题", rows[:2], 0, 232).text == "unknown"


def test_competing_clause_tags_participate_in_event_loss():
    with torch.random.fork_rng():
        torch.manual_seed(615)
        m = Bound().eval()
        x = inputs(["先不要开口，听我说吧", "之前谁碰谁"])
        ctx = vector([("hug", "actor", "cat"), ("none", "none", "cat")], CONTEXT)
        a, b, c, t = m(*x, ctx)
        assert t.shape == (*x[0].shape, 3)
        (a[:, 1] + b[:, 1] + c[:, 1]).sum().backward()
        assert (m.relevance[-1].weight.grad.abs().sum() > 0).item()
        assert all(torch.isfinite(p.grad).all() for p in m.parameters() if p.grad is not None)

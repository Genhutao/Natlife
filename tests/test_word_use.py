"""No local training artifacts required. Only accepted evidence can be used."""

from dataclasses import replace
from types import SimpleNamespace as NS
from unittest.mock import patch

import pytest
import torch

from natlife.dialogue_state import MAX_NAME
from natlife.joint_session import Notion, remember
from natlife.timeline import symbols
from natlife.word_focus import INTENTS, Focus, Link
from natlife.word_use import Use
from natlife.word_use_session import meaning, propose, recent_pair


def make():
    rows = (
        Notion(1, 10, "none", "persona", meaning="name"),
        Notion(2, 11, "none", "talk", meaning="origin"),
    )
    flow = NS(context=NS(day=42, turn=2), notions=rows, sends=0)
    voice = NS(say=lambda k, v: "X Y" if k == "connected" else k, spell=lambda x: "-".join(x))
    reader = NS(link=NS(predict=lambda a, b: ("connected", 0.99)))
    return NS(
        turn=2,
        live_flow=flow,
        active_role="none",
        floor_action="pass",
        simulation=None,
        suspended=False,
        delayed=None,
        system=NS(word_use=reader, word_voice=voice, imitation_voice=voice),
    )


def read(c, action="relate", value="", now=13):
    c.system.word_use.read = lambda t, ctx: Use(action, "once", value, 0.99)
    text = "这两句有关联吗" if action == "relate" else "test"
    return propose(c, text, 42, 1, now=now)


def test_explanation_uses_two_prior_turns():
    c = make()
    reply = read(c)
    assert reply.sources == (1, 2, 3)
    assert reply.text == "about_name about_origin"
    assert reply.details["topics"] == ["name", "origin"]
    assert "test" not in repr(c.live_flow)
    assert meaning({"style": "word_use", "operation": {"intent": "origin"}}) == "origin"


@pytest.mark.parametrize("change", ["day", "expired", "role", "gap", "send", "revoked", "unknown"])
def test_unsupported_pair(change):
    c = make()
    f = c.live_flow
    a, b = f.notions
    if change == "day":
        f.context.day -= 1
    if change == "expired":
        a = replace(a, created=-707)
    if change == "role":
        a = replace(a, role="cat")
    if change == "gap":
        c.turn = f.context.turn = 3
    if change == "send":
        f.sends = 1
    if change == "revoked":
        b = replace(b, revoked=True)
    if change == "unknown":
        a = replace(a, meaning="")
    f.notions = (a, b)
    assert not recent_pair(c, 42, 13)
    assert read(c).sources == (4 if change == "gap" else 3,)
    assert read(c).text == "need_pair"


def test_contextual_call_has_nonrenewing_root():
    c = make()
    c.live_flow.notions = tuple(replace(r, origin=1, sound="bark") for r in c.live_flow.notions)
    for turn in range(3, 6):
        answer = read(c, "call")
        assert answer.details["origin"] == 1
        assert answer.sources == (1, turn - 1, turn)
        c.turn = turn
        out = dict(style="imitation", operation=answer.report(), sources=answer.sources)
        f = c.live_flow
        f.notions = remember(f, 42, c, out, NS(topic=None, mood="neutral"), 13)
        f.context.turn = turn
    assert read(c, "call") is None


def test_dispute_proposes_erase_only_for_the_recalled_name():
    c = make()
    t = torch.zeros(1, MAX_NAME, dtype=torch.long)
    ids = list(symbols("梅雨"))
    t[0, : len(ids)] = torch.tensor(ids)
    c.cast_weights = object()
    before = c.cast_weights
    change = NS(route="forget_peer", updated=object())

    def revoke(cue, role, prior, day, turn):
        assert cue.cue == "erase_my_name" and prior is before and turn == 3
        return change

    c.system.theatre = NS(memory=NS(binding=NS(propose=revoke)))
    with patch("natlife.joint_session.name", return_value=(t, 1)):
        assert read(c, "reject_label", "晨露").binding is None
        assert read(c, "say_label").text == "梅雨"
        same = read(c, "reject_label", "梅雨")
        assert same.sources == (1, 3) and same.binding is change
        assert c.cast_weights is before


def test_pair_features_do_not_depend_on_labels_or_current_words():
    feats = Link.features(
        [("origin", "name"), ("origin", "origin"), ("name", "label"), ("imitate", "repeat")]
    )
    assert feats.tolist() == [[1, 0], [1, 1], [0, 1], [1, 0]]
    assert len(INTENTS) == len(set(INTENTS))
    m = Focus().eval()
    assert m.read("") is None and m.read("过长" * 120) is None


def test_listen_request_is_not_misclassified_as_relation_query():
    c = make()
    c.system.word_use.read = lambda text, ctx: Use("relate", "once", "", 0.99)
    assert propose(c, "我有点难过，先听我说两句。今天方案被否了。", 42, 1, now=13) is None
    assert propose(c, "这两句有关联吗", 42, 1, now=13) is not None

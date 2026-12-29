"""Check that the referent has a speaker, a lifetime and an evidence type."""

from types import SimpleNamespace as NS

import pytest
import torch

from natlife.invite_session import event as invitation_event
from natlife.joint_session import Notion, remember
from natlife.relationship import EMPTY, SCOPED, Relation, RelationNet, indicators, parts
from natlife.relationship_scope_fit import bind, contexts
from natlife.relationship_session import describe_relation, relate

SELF = ("agent", "agent", "warm", "question")
MINE = ("user", "user", "cold", "said")


def session():
    items = tuple(
        Notion(i, i * 20, "none", "affection", relation=MINE, witnesses=tuple(range(1, i + 1)))
        for i in range(1, 12)
    )
    return NS(
        active_role="none",
        turn=11,
        system=NS(joint_voice=NS(say=lambda angle, *_: angle)),
        live_flow=NS(notions=items, context=NS(day=5, turn=11), sends=0),
    )


def reader(expected, readout):
    def read(text, history):
        assert history == expected
        return readout

    return NS(focus=SCOPED[1], understand=read)


def test_evidence_not_inherited_by_a_new_question():
    c = session()
    r = Relation("ask", "user", "user", "cold", "user_known_hurt", True, 0.995)
    response = relate(c, reader(MINE, r), "opaque", 5, 1, 235)
    assert response.sources == tuple(range(6, 13))
    op = response.report()
    assert op["relationship_focus"] == ("user", "user", "cold", "question")
    assert op["linked"] and op["origin"] == 11
    assert "上一轮" in describe_relation(op, [], "none")
    c.turn += 1
    item = remember(
        c.live_flow,
        5,
        c,
        dict(style="conversation", operation=op, sources=response.sources, text="never store this"),
        NS(topic=None, mood="neutral"),
        235,
    )[-1]
    assert item.relation == op["relationship_focus"]
    assert "never store" not in repr(item)
    assert bind(("ask", "user", "reflexive", "warm"), item.relation)[0] == "user_regard"


@pytest.mark.parametrize(
    "change", ["expiry", "future", "branch", "day", "role", "idle", "interruption", "ablate"]
)
def test_discourse_does_not_cross_boundary(change):
    c = session()
    if change == "branch":
        c.live_flow.context.turn = 12
    if change == "role":
        c.active_role = "cat"
    if change == "idle":
        c.live_flow.sends = 1
    if change == "interruption":
        c.live_flow.notions = c.live_flow.notions[:-1]
    r = Relation("refer", "user", "user", "warm", "about_user", True, 0.99)
    answer = relate(
        c,
        reader(EMPTY, r),
        "opaque",
        6 if change == "day" else 5,
        0,
        {"expiry": 460, "future": 219}.get(change, 230),
        without="focus" if change == "ablate" else "",
    )
    assert answer is None


@pytest.mark.parametrize(
    "form,owner,target,angle,evidence",
    [
        ("conditional", "user", "user", "self_possible", "question"),
        ("report", "other", "speech_self", "quoted_self", "report"),
        ("report", "other", "speech", "quoted_care", "report"),
        ("state", "user", "user", "user_hurt", "said"),
        ("attribute", "other", "other", "third_hurt", "report"),
        ("item", "agent", "cooking", "cook", "question"),
        ("item", "agent", "food", "taste_dish", "question"),
        ("item", "agent", "work", "taste_work", "question"),
        ("item", "agent", "pastime", "activity_like", "question"),
        ("ask", "agent", "agent", "self_regard", "question"),
    ],
)
def test_direct_evidence_and_render(form, owner, target, angle, evidence):
    r = Relation(form, owner, target, "warm", angle, False, 0.995)
    reply = relate(session(), reader(MINE, r), "opaque", 5, 0, 230)
    assert reply.sources == (12,) and reply.text == angle
    meta = reply.report()
    assert meta["relationship_focus"] == (*meta["relation"], evidence)
    assert not meta["executed"] and not meta["linked"]
    assert describe_relation(meta, [], "none")


def test_question_may_use_what_the_user_said_but_never_reports_or_guesses():
    slots = ("ask", "user", "reflexive", "warm")
    assert bind(slots, MINE) == ("user_known_hurt", "user", "user", "cold", "linked")
    for e in ("question", "report", "none"):
        assert bind(slots, (*MINE[:3], e)) == ("user_regard", "user", "user", "warm", "direct")
    assert bind(("ask", "agent", "reflexive", "warm"), MINE) == (
        "self_regard",
        "agent",
        "agent",
        "warm",
        "direct",
    )
    assert not relate(
        session(),
        reader(MINE, Relation("ask", "user", "user", "cold", "user_known_hurt", True, 0.93)),
        "opaque",
        5,
        0,
        230,
    )


def test_network_learns_all_axes():
    m = RelationNet(SCOPED)
    sample = contexts()
    h = indicators(parts(sample, m.focus), m.focus)
    y = m(torch.ones(len(sample), 8, dtype=torch.long), h)
    assert [z.shape[1] for z in y] == [len(axis) for axis in (*m.surface, *m.result)]
    sum(z.square().mean() for z in y).backward()
    for layer in [m.emb, m.attention, m.classify[-1], m.bind[-1]]:
        assert torch.isfinite(layer.weight.grad).all() and layer.weight.grad.abs().sum().item() > 0


def test_asking_whether_agent_loves_user_does_not_create_bond():
    c = NS(active_role="none")
    context = NS(hold=False, topic=None, mood="neutral", refs=(), signals=(0.0, 0.0, 0.0, 0.0, 0.0))
    question = dict(
        style="conversation",
        operation=dict(intent="relationship", relation=("agent", "user", "warm"), form="ask"),
    )
    assert invitation_event(c, context, question) == "other"
    stated = dict(
        style="conversation",
        operation=dict(intent="relationship", relation=("agent", "user", "warm"), form="state"),
    )
    assert invitation_event(c, context, stated) == "bond"

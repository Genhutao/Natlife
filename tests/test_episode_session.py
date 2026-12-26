from dataclasses import replace
from types import SimpleNamespace

from natlife.episode_graph import Answer, Episode, Evidence, GraphState
from natlife.episode_session import Snapshot, accept, explain, in_scene, propose, recent
from natlife.referent_share import Event, Row
from natlife.referent_share_session import Scene


def scene():
    c = SimpleNamespace(active_role="cat", turn=5, _origin=lambda _: 1, episodes=None)
    c.share_trace = Scene(17, 5, "cat", 1, (Row(Event("stock", "蒸饺"), (2, 4), 8.0),))
    return c


def test_hint_is_local_singular_recent_and_not_hearsay():
    c = scene()
    assert recent(c, 17, 12.0).fact.item == "蒸饺"
    assert not recent(c, 18, 12.0)
    assert not recent(c, 17, 250.0)
    s = c.share_trace
    row = s.rows[0]
    for rows in (
        (row, row),
        (replace(row, active=False),),
        (replace(row, fact=Event("reported", "蒸饺")),),
    ):
        c.share_trace = replace(s, rows=rows)
        assert recent(c, 17, 12.0) is None


def test_implicit_owner_keeps_antecedents_when_scene_expires_and_question_is_grounded():
    c = scene()
    edge = Evidence("user", 6, "give", "蒸饺", "何月", "", 0.95)

    def advance(state, text, *, turn_id, recent_item):
        if turn_id == 6:
            assert recent_item == "蒸饺"
            return GraphState((Episode("user", 6, (edge,)),)), None
        assert recent_item is None
        return state, Answer("holder", "蒸饺", "何月", (edge,), 0.95)

    c.system = SimpleNamespace(episode_graph=SimpleNamespace(step=advance))
    pending, reply = propose(c, "全交给何月了", 17, 0, 9.0)
    assert reply is None and c.episodes is None
    c.episodes = accept(c, pending, {"style": "word_use"})
    c.turn = 6
    _, reply = propose(c, "蒸饺在谁那儿", 17, 1, 11.0)
    assert reply.text == "何月" and reply.sources == (1, 2, 4, 6)
    assert len(reply.report()["edges"]) == 1
    c.active_role = "none"
    assert not in_scene(c, 17).graph.episodes
    assert accept(c, pending, {"style": "role_exit"}) is None


def test_preview_and_quotes_cannot_create_or_justify_facts():
    c = scene()
    edge = Evidence("user", 4, "inside", "手镯", "木盒", "", 0.99)
    ep = Episode("user", 4, (edge,))
    old = Snapshot(17, "cat", 1, GraphState((ep,)))
    c.episodes = old
    reply = Answer("where", "手镯", "木盒", (edge,), 0.94)
    tentative = replace(old, graph=GraphState((replace(ep, turn_id=6, last_answer=reply),)))
    assert accept(c, tentative, {"style": "verbatim"}).graph.episode().live == (edge,)
    assert accept(c, tentative, {"style": "other"}).graph.episode().last_answer is None
    assert accept(c, tentative, {"style": "episode"}).graph.episode().last_answer == reply
    assert c.episodes == old


def test_display_preserves_order_and_does_not_edit_entity_substrings():
    chain = (
        Evidence("user", 1, "inside", "我的世界", "纸盒", "", 0.98),
        Evidence("user", 2, "held", "纸盒", "我", "", 0.91),
    )
    text = explain(chain)
    assert "我的世界" in text and "你拿着纸盒" in text and text.index("纸盒") < text.index("你")

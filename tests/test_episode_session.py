from dataclasses import replace
from types import SimpleNamespace

from natlife.episode_graph import (
    MAX_EDGES,
    MAX_HISTORY,
    Answer,
    Episode,
    EpisodeGraph,
    Evidence,
    Focus,
    GraphState,
)
from natlife.episode_graph_reader import Reading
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
        (replace(row, fact=Event("stock", "蒸饺", reporter="王妍")),),
        (replace(row, sources=(2, 6)),),
        (replace(row, fact=Event("stock")),),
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
    for suppressed in ({"ended": False}, {"outgoing": False}, {"text": ""}):
        out = accept(c, tentative, {"style": "episode", **suppressed})
        assert out.graph.episode().last_answer is None
    assert c.episodes == old


def test_display_preserves_order_and_does_not_edit_entity_substrings():
    chain = (
        Evidence("user", 1, "inside", "我的世界", "纸盒", "", 0.98),
        Evidence("user", 2, "held", "纸盒", "我", "", 0.91),
    )
    text = explain(chain)
    assert "我的世界" in text and "你拿着纸盒" in text and text.index("纸盒") < text.index("你")


NAMES = ("name",) * 3
ELLIPSIS = ("thing", "name", "person")


def conversation():
    c = SimpleNamespace(active_role="none", actor=0, turn=0, episodes=None)
    c._origin = lambda _: c.actor
    names = SimpleNamespace(match=lambda _names, _mention: [])
    c.system = SimpleNamespace(episode_graph=EpisodeGraph(None, names))
    return c


def advance(c, op, subject="", target="", actor="", refs=NAMES, *, day=17, role=None, style=None):
    """Drive the real graph with one typed reading, without loading a model."""
    reading = Reading(op, subject, target, actor, refs, 1.0) if op else None
    calls = []

    def read(text):
        calls.append(text)
        return reading

    reader = SimpleNamespace(read=read)
    c.system.episode_graph.reader = reader
    pending, reply = propose(c, "本轮", day, 0, 12.0)
    assert calls == ["本轮"] and c.system.episode_graph.reader is reader
    c.turn += 1
    if role is not None:
        c.active_role, c.actor = role, c.turn if role != "none" else 0
    style = style or ("episode" if reply else "other")
    c.episodes = accept(c, pending, {"style": style}, day=day)
    return reply


def test_role_switch_parks_only_accepted_real_facts_and_drops_discourse_focus():
    c = conversation()
    advance(c, "inside", "印章", "布袋")
    advance(c, "place", "布袋", "办公室")
    assert advance(c, "where", "印章").sources == (1, 2)
    real = c.episodes
    # Even a spurious graph proposal on the entry turn must not be parked.
    advance(c, "place", "布袋", "门口", role="cat", style="role_prompt")
    assert c.episodes.reality.graph.episode().live == real.graph.episode().live
    assert c.episodes.reality.graph.episode().focus == Focus()
    assert c.episodes.reality.graph.episode().last_answer is None
    assert not advance(c, "where", "印章")
    advance(c, "place", "印章", "窗台")
    assert advance(c, "where", "印章").sources == (4, 6)
    advance(c, None, role="fox")
    assert not advance(c, "where", "印章")
    advance(c, "place", "印章", "草丛")
    assert advance(c, "where", "印章").sources == (8, 10)
    advance(c, None, role="fox")  # same character, new actor origin
    assert not advance(c, "where", "印章")
    advance(c, None, role="none", style="role_exit")
    assert c.episodes.reality is None
    assert not advance(c, "why_evidence")
    assert not advance(c, "where", "它", refs=("thing", "name", "name"))
    restored = advance(c, "where", "印章")
    assert (restored.text, restored.sources) == ("办公室", (1, 2))
    advance(c, None, role="cat")
    assert not advance(c, "where", "印章")


def test_role_restore_survives_skipped_entry_but_not_day_change_reset_or_feedback():
    c = conversation()
    advance(c, "place", "摆钟", "壁炉")
    c.active_role, c.actor = "cat", 2
    c.episodes = accept(c, c.episodes, {"style": "other"}, day=17)
    assert c.episodes.reality is not None
    parked = c.episodes
    assert accept(c, parked, {"style": "other"}, day=18) is None
    assert accept(c, parked, {"corrected": True}, day=17) is None
    assert accept(c, None, {"style": "other"}, day=17) is None
    assert in_scene(c, 18).reality is None
    c.active_role = "none"
    assert accept(c, parked, {"style": "role_exit"}, day=17).graph.episode().live
    assert accept(c, parked, {"style": "role_exit"}, day=18) is None
    c.episodes = None
    assert not advance(c, "where", "摆钟")


def test_restored_relay_keeps_its_real_sources_without_an_unspoken_role_proposal():
    c = conversation()
    advance(c, "held", "票夹", "辛云")
    advance(c, "relay", "", "池林", "她", ELLIPSIS)
    real = c.episodes
    c.turn -= 1
    assert propose(c, "重放", 17, 0, 13.0) == (real, None)
    c.turn += 1
    advance(c, None, role="cat")
    advance(c, "give", "票夹", "冯凯", "程杰")
    assert advance(c, "holder", "票夹").sources == (3, 4)
    advance(c, "give", "票夹", "钱春", "冯凯", role="none", style="role_exit")
    restored = advance(c, "holder", "票夹")
    assert (restored.text, restored.sources) == ("池林", (1, 2))
    assert real.graph.episode().live == c.episodes.graph.episode().live


def test_implicit_relay_traces_only_its_container_holder_and_prior_transfers():
    c = conversation()
    advance(c, "place", "账本", "书架")
    advance(c, "inside", "线轴", "针线盒")
    advance(c, "held", "针线盒", "黎元")
    advance(c, "place", "她", "菜场", refs=("person", "name", "name"))
    assert advance(c, "holder", "线轴").sources == (2, 3)
    assert advance(c, "why_evidence").sources == (2, 3)
    advance(c, "relay", "", "陈苇", "她", ELLIPSIS)
    moved = advance(c, "holder", "线轴")
    assert (moved.text, moved.sources) == ("陈苇", (2, 3, 7))
    assert moved.report()["edges"] == [{"kind": "give", "turn": 7, "replaces": 2}]
    assert moved.report()["antecedents"] == [{"turn": 7, "sources": [2, 3]}]
    proof = advance(c, "why_evidence")
    assert proof.sources == moved.sources and "菜场" not in proof.text
    assert "黎元" in proof.text and "陈苇" in proof.text
    advance(c, "relay", "", "杜蕾", "她", ELLIPSIS)
    assert advance(c, "holder", "线轴").sources == (2, 3, 7, 10)
    # A new self-contained assertion does not depend on the old path.
    advance(c, "give", "线轴", "秦玉", "许闻")
    assert advance(c, "holder", "线轴").sources == (12,)
    assert advance(c, "actor", "线轴").sources == (12,)
    advance(c, "relay", "", "周驰", "他", ELLIPSIS)
    assert advance(c, "holder", "线轴").sources == (12, 15)
    assert c.episodes.graph.episode().path("线轴")[0].actor == "秦玉"


def test_share_anchors_survive_the_next_implicit_relay_but_not_a_new_named_focus():
    c = conversation()
    c.active_role, c.actor, c.turn, c.share_trace = "cat", 1, 5, scene().share_trace
    advance(c, "relay", "", "赵明", refs=("thing", "name", "name"))
    advance(c, "relay", "", "袁冰", "她", ELLIPSIS)
    assert advance(c, "holder", "蒸饺").sources == (1, 2, 4, 6, 7)
    c = conversation()
    c.active_role, c.actor, c.turn, c.share_trace = "cat", 1, 5, scene().share_trace
    advance(c, "held", "梳子", "李星")
    c.share_trace = replace(c.share_trace, turn=c.turn)
    advance(c, "relay", "", "小乔", "她", ELLIPSIS)
    assert advance(c, "holder", "梳子").sources == (1, 6, 7)
    assert not advance(c, "holder", "蒸饺")


def test_repeated_confirmation_is_not_a_move_and_named_correction_drops_old_sources():
    c = conversation()
    c.system.places = SimpleNamespace(voice=SimpleNamespace(utter=lambda kind, *_args, **kw: kind))
    assert advance(c, "place", "长柄伞", "鞋柜").text == "present"
    advance(c, "place", "雨衣", "阳台")
    repeated = advance(c, "place", "长柄伞", "鞋柜")
    assert (repeated.text, repeated.sources) == ("present", (1, 3))
    assert advance(c, "where", "长柄伞").sources == (1, 3)
    c.system.episode_graph.names.match = lambda names, mention: (
        ["长柄伞"] if mention == "伞" else []
    )
    changed = advance(c, "place", "伞", "窗边")
    assert (changed.text, changed.sources) == ("moved", (5,))
    assert advance(c, "where", "长柄伞").sources == (5,)
    advance(c, "deny", "长柄伞", "窗边")
    assert not c.episodes.antecedents
    assert not advance(c, "where", "长柄伞")
    assert advance(c, "where", "雨衣").sources == (2,)


def test_named_item_does_not_inherit_an_unrelated_site_after_it_moves():
    c = conversation()
    advance(c, "place", "公章", "仓房")
    advance(c, "place", "画轴", "那里", refs=("name", "site", "name"))
    # The first two records are necessary only while resolving "there".
    assert advance(c, "where", "画轴").sources == (1, 2)
    advance(c, "place", "它", "走廊", refs=("thing", "name", "name"))
    moved = advance(c, "where", "画轴")
    assert (moved.text, moved.sources) == ("走廊", (2, 4))


def test_question_sources_are_not_facts_and_another_expert_cannot_leave_a_hidden_answer():
    c = conversation()
    advance(c, "place", "余平", "桥头")
    advance(c, "held", "望远镜", "余平")
    question = advance(c, "where", "她", refs=("person", "name", "name"))
    assert question.sources == (1, 2)
    assert advance(c, "why_evidence").sources == (1, 2)
    advance(c, "where", "余平", style="other")
    assert not c.episodes.answer_refs
    assert c.episodes.graph.episode().focus == Focus()
    assert not advance(c, "why_evidence")
    advance(c, "where", "余平")
    c.episodes = accept(c, c.episodes, {"style": "word_use"}, day=17)
    assert not advance(c, "why_evidence")
    for style in ("verbatim", "request", "role_prompt"):
        advance(c, "place", "余平", "海边", style=style)
        assert advance(c, "where", "余平").sources == (1,)


def test_long_chain_stays_bounded_and_eviction_removes_old_dependencies():
    c = conversation()
    advance(c, "held", "笔架", "甲")
    for i in range(2 * MAX_HISTORY):
        advance(c, "relay", "", f"收件人{i}", "他", ELLIPSIS)
    support = advance(c, "holder", "笔架").sources
    assert len(support) == MAX_HISTORY + 1 and support[0] == 1
    assert len(c.episodes.antecedents) == 1
    for i in range(MAX_EDGES + 1):
        advance(c, "place", f"物品{i}", "前台")
        advance(c, "place", f"物品{i}", "前台")
    ep = c.episodes.graph.episode()
    assert len(ep.live) == len(c.episodes.antecedents) == MAX_EDGES
    assert len(ep.history) == MAX_HISTORY
    assert set(dict(c.episodes.antecedents)) == {e.turn_id for e in ep.live}
    assert not advance(c, "where", "笔架")

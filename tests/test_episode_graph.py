"""State semantics run without weights. End-to-end tests use the local CPU checkpoint."""

import pytest

torch = pytest.importorskip("torch")

from natlife.episode_graph import MAX_EDGES, MAX_HISTORY, EpisodeGraph, GraphState
from natlife.episode_graph_reader import MODEL, Reading


class LiteralReader:
    def read(self, payload):
        return Reading(*payload.split("|"), ("name",) * 3, 1.0)


class ExactNames:
    def match(self, names, mention):
        return []


def test_versioned_edges_do_not_mutate_or_leak():
    graph = EpisodeGraph(LiteralReader(), ExactNames())
    initial, _ = graph.step(GraphState(), "inside|a|b|person", source="one", turn_id=3)
    old, _ = graph.step(initial, "place|b|c|", source="one", turn_id=5)
    new, _ = graph.step(old, "place|b|d|", source="one", turn_id=9)
    isolated, _ = graph.step(new, "place|b|secret|", source="two", turn_id=1)
    assert graph.step(isolated, "where|a||", source="two")[1] is None
    assert graph.step(old, "where|a||", source="one")[1].value == "c"
    _, answer = graph.step(isolated, "where|a||", source="one")
    assert answer.value == "d"
    assert [e.turn_id for e in answer.evidence] == [3, 9]
    assert {e.source for e in answer.evidence} == {"one"}
    assert answer.evidence[-1].supersedes == 5
    assert [e.turn_id for e in new.episode("one").history] == [5]
    duplicate, _ = graph.step(isolated, "place|b|spoof|", source="one", turn_id=9)
    assert duplicate == isolated


def test_cycle_retraction_and_bounds():
    graph = EpisodeGraph(LiteralReader(), ExactNames())
    state, _ = graph.step(GraphState(), "inside|a|b|")
    state, _ = graph.step(state, "inside|b|c|")
    state, _ = graph.step(state, "inside|c|a|")
    assert graph.step(state, "where|a||")[1].value == "c"
    state, _ = graph.step(state, "deny|b|wrong|")
    assert graph.step(state, "where|a||")[1].value == "c"
    state, _ = graph.step(state, "deny|b|c|")
    assert graph.step(state, "where|a||")[1].value == "b"
    assert graph.step(state, "where|b||")[1] is None
    for i in range(MAX_EDGES * 2):
        state, _ = graph.step(state, f"place|a{i}|desk|")
        state, _ = graph.step(state, f"place|a{i}|new|")
    assert len(state.episode().live) <= MAX_EDGES
    assert len(state.episode().history) == MAX_HISTORY


@pytest.fixture(scope="module")
def graph():
    if not MODEL.exists():
        pytest.skip("run python -m natlife.episode_graph_train for CPU integration tests")
    return EpisodeGraph.load()


def steps(graph, *texts):
    state = GraphState()
    for text in texts:
        state, answer = graph.step(state, text)
    return state, answer


def test_grounded_alias_and_correction(graph):
    state, first = steps(graph, "叶青把茶杯放进铁盒", "铁盒挪到书房", "杯子在哪")
    assert first.value == "书房"
    assert [e.turn_id for e in first.evidence] == [1, 2]
    state, _ = graph.step(state, "我说错了，铁盒在阁楼")
    state, second = graph.step(state, "那杯子在哪")
    assert second.value == "阁楼"
    assert [e.turn_id for e in second.evidence] == [1, 4]
    state, why = graph.step(state, "你是怎么知道的？")
    assert why.relation == "why_evidence"
    assert why.evidence == second.evidence
    assert graph.step(state, "你是怎么知道的？")[1] is None


def test_chain_through_holder_and_actor(graph):
    state, answer = steps(
        graph, "韩琦把胶卷放进了铜匣", "铜匣在黑皮包里", "白霜拿着黑皮包", "她去了体育馆", "胶卷现在在哪"
    )
    assert answer.value == "体育馆"
    assert len(answer.evidence) == 4
    assert graph.step(state, "胶卷归谁保管")[1].value == "白霜"
    assert graph.step(state, "谁把胶卷放进了铜匣")[1].value == "韩琦"
    assert graph.step(state, "谁把胶卷放进了塑料罐")[1] is None


def test_recent_item_and_elliptical_transfer(graph):
    assert graph.step(GraphState(), "都转给安然了")[0].episode().live == ()
    state, _ = graph.step(GraphState(), "都转给安然了", recent_item="雕花木牌", turn_id=11)
    answer = graph.step(state, "雕花木牌在谁手里")[1]
    assert answer.value == "安然"
    assert answer.evidence[0].turn_id == 11
    state, _ = graph.step(state, "她又转给了阿城")
    assert graph.step(state, "雕花木牌在谁手里")[1].value == "阿城"
    state, _ = graph.step(state, "赵玉又转给了陈云")
    assert graph.step(state, "雕花木牌在谁手里")[1].value == "阿城"
    assert graph.step(state, "画报在哪里", recent_item="雕花木牌")[1] is None


def test_followup_proof_expires_and_is_scoped(graph):
    state, answer = steps(graph, "纸箱在后备箱", "后备箱在仓库", "纸箱在哪")
    assert answer.value == "仓库"
    assert graph.step(state, "你怎么知道的", source="second")[1] is None
    assert graph.step(state, "你怎么知道的", turn_id=20)[1] is None
    switched, _ = graph.step(state, "换个话题，聊聊天气")
    assert graph.step(switched, "你怎么知道的")[1] is None
    assert graph.step(switched, "它在哪")[1] is None


def test_sources_cannot_complete_each_others_paths(graph):
    state, _ = graph.step(GraphState(), "叶青把茶杯放进铁盒", source="east", turn_id=23)
    state, _ = graph.step(state, "铁盒挪到书房", source="west", turn_id=12)
    assert graph.step(state, "杯子在哪", source="west", turn_id=13)[1] is None
    answer = graph.step(state, "杯子在哪", source="east", turn_id=24)[1]
    assert answer.value == "铁盒"
    assert [(e.source, e.turn_id) for e in answer.evidence] == [("east", 23)]
    assert (
        graph.step(state, "她把它交给了赵欢", source="west")[0].episode("west").live
        == state.episode("west").live
    )


def test_ambiguous_refs_and_nondirect_speech(graph):
    state, _ = steps(graph, "叶青把茶杯放进铁盒", "张华把水杯放进皮箱")
    assert len(state.episode().live) == 2
    assert graph.step(state, "杯子在哪")[1] is None
    for sentence in (
        "听说茶杯在阁楼",
        "请把茶杯放到客厅",
        "要是茶杯在客厅呢",
        "茶杯在厨房吗",
        "我在想你",
    ):
        branch, answer = graph.step(state, sentence)
        assert branch.episode().live == state.episode().live
        assert answer is None
    assert graph.step(state, "茶杯在哪")[1].value == "铁盒"


def test_anaphora_after_holder_and_original_actor_queries(graph):
    state, answer = steps(
        graph,
        "展璐把孔雀翎递给了冯悦",
        "她转手把它交给了彭越",
        "现在孔雀翎在谁手里呀",
        "那孔雀翎是谁给的呢",
    )
    assert answer.value == "冯悦"
    state, _ = graph.step(state, "他又转给了黎妍")
    answer = graph.step(state, "最后孔雀翎在谁那儿")[1]
    assert answer.value == "黎妍"
    assert answer.evidence[0].actor == "彭越"


def test_container_and_transfers_after_explanation(graph):
    state, answer = steps(graph, "叶青把茶杯放进铁盒", "铁盒挪到书房", "杯子是装在哪里的？")
    assert (answer.relation, answer.value) == ("container", "铁盒")
    state, held = steps(graph, "晓玲把铅笔放进了米色笔袋", "小夏拿走了米色笔袋", "铅笔在谁手上")
    assert held.value == "小夏"
    state, why = graph.step(state, "你怎么知道的")
    assert why.evidence == held.evidence
    state, _ = graph.step(state, "她又给了晓南")
    state, moved = graph.step(state, "那支铅笔呢？")
    assert moved.value == "晓南"
    assert moved.evidence[0].actor == "小夏"

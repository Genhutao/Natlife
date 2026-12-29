"""Conservative explicit-evidence closure for long where-chains."""
import pytest

torch = pytest.importorskip("torch")

from natlife.concept_train import ROOT
from natlife.growth_language import EDGES, Reading
from natlife.growth_memory import Episodes, Experience, Growth, codes
from natlife.place_bridge import ConceptLink


def trained_graph():
    names = ("n1_conflicts", "n1_sprout_clues")
    if not all((ROOT / "adapters" / (name + ".pt")).is_file() for name in names):
        pytest.skip("requires local growth checkpoints")
    torch.set_num_threads(1)
    return Growth.load(cursor="n1_conflicts", encoder="n1_sprout_clues", branches=True)


def write_chain(graph, *, include_final=True):
    mem = Experience()
    rows = [
        ("container", "钥匙", "盒子"),
        ("container", "盒子", "背包"),
        ("located", "背包", "车"),
    ]
    if include_final:
        rows.append(("located", "车", "车库"))
    day = 121
    for turn, (act, subject, value) in enumerate(rows, 1):
        mem = graph.record(mem, Reading(act, subject, value, 0.99, 0.9), day, turn)
    return mem, day


def test_four_hop_container_location_chain_reaches_the_real_terminal_place():
    graph = trained_graph()
    mem, day = write_chain(graph)
    path = graph.query(mem, codes("钥匙"), "where", day)
    assert path.settled and path.value == "车库"
    assert [EDGES[i] for i in path.relations] == ["container", "container", "located", "located"]
    assert path.sources == (1, 2, 3, 4)
    assert path.confidence >= 0.78
    linked = ConceptLink(graph, mem).recall(("thing", "钥匙", "position"), 5, day)
    assert linked is not None and linked.record.value == "车库"
    assert set(linked.record.refs()) >= {1, 2, 3, 4} or linked.route == (1, 2, 3, 4)


def test_closure_stops_without_a_unique_terminal_row():
    graph = trained_graph()
    missing, day = write_chain(graph, include_final=False)
    path = graph.query(missing, codes("钥匙"), "where", day)
    assert path.settled and path.value == "车"
    # A newer conflicting location for the same object must not extend either.
    base, day = write_chain(graph)
    extra = graph.record(base, Reading("located", "车", "修理厂", 0.99, 0.9), day, 5)
    conflict = Episodes(*[col.clone() for col in extra.episodic])
    conflict.source[-1] = 4  # same newest observation turn as 车库, different target
    path = graph.query(Experience(episodic=conflict), codes("钥匙"), "where", day)
    assert path.settled and path.value == "车"
    assert "车库" not in path.words and "修理厂" not in path.words

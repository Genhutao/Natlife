"""No model downloads. Check invariants even when the trained local adapters are absent."""

import pytest
import torch

from natlife.cue_archive import MAX_ARCHIVE, Trace, fetch, footprint, update
from natlife.experience_rows import Example, learn, reclassify
from natlife.experience_state import dump_experience, load_experience
from natlife.growth_memory import Experience
from natlife.growth_session import Acquired
from natlife.plasticity import Consolidator
from natlife.spreading import Evidence, mentions


def edge(a, b, i):
    return Trace((a,), (b,), 0, i, 0.3, i)


def test_shared_cue_branches_with_old_and_live_intermediate():
    traces = (edge(11, 12, 1), edge(12, 15, 2), edge(13, 15, 3), edge(12, 11, 4), edge(30, 31, 5))
    hits, ok = fetch(traces, (((11,), (13,)),), (11,))
    assert ok and [t.source for t in hits] == [1, 2, 3, 4]
    # A discovered but unrelated, overridden or contradictory memory is not evidence.
    origins = mentions(((2, 1), (3, 1), (4, 3)), (2, 4))
    assert origins == ((1, 2), (3, 4), (1, 3))
    e = Evidence(
        routes=((2, 5), (4, 6)), revised=(7,), alternatives=((3, 8),), related=(9,), origins=origins
    )
    assert e.support == (2, 5, 4, 6, 1, 3)
    assert e.report()["origins"] == origins


def test_forgetting_marks_affected_key():
    rows = tuple(edge(10 + i, 12, i + 1) for i in range(MAX_ARCHIVE))
    archived, missing = update(rows, 0, edge(20, 21, MAX_ARCHIVE + 1))
    assert len(archived) == MAX_ARCHIVE
    assert missing & footprint((10,))
    assert not missing & footprint((11,))
    assert rows[0] not in archived


@torch.no_grad()
def test_repetition_correction_and_reclassification_change_individual_weights():
    net = Consolidator().eval()
    a = Example((40,), (50,), 1, 1, 2)
    rows = learn(net, (), 4, (10,), a)
    assert learn(net, rows, 4, (10,), a._replace(day=2, outcome_source=3)) is rows
    rows = learn(net, rows, 4, (10,), Example((41,), (51,), 2, 4, 5))
    assert rows[0].learned.weight.shape == (1, 2)
    assert rows[0].learned.exposure.tolist() == [[2.0, 1.0]]
    revised = learn(net, rows, 4, (10,), a._replace(outcome=(51,), day=3, outcome_source=6))
    assert revised[0].labels == ((51,),) and rows[0].labels == ((50,), (51,))
    assert learn(net, revised, 4, (10,), a) is revised
    moved = reclassify(net, revised, (40,), (11,), 7, 4)
    assert [r.group for r in moved] == [(10,), (11,)]
    assert [r.support[0].member for r in moved] == [(41,), (40,)]
    e = Experience(trends=moved)
    assert Acquired(e).metrics()["parameters"] == 2
    loaded = load_experience(dump_experience(e))
    assert torch.equal(loaded.trends[0].learned.weight, moved[0].learned.weight)
    corrupt = dump_experience(e)
    corrupt["trends"][0]["fast"]["weight"] = torch.tensor([[float("nan")]])
    with pytest.raises(ValueError):
        load_experience(corrupt)


def test_ancestry_cannot_point_back_from_future_or_cycle():
    for pairs in (((3, 4),), ((3, 2), (2, 3)), ((4, 2), (4, 3))):
        with pytest.raises(ValueError):
            load_experience(dump_experience(Experience(parents=pairs)))

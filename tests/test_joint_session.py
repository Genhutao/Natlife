"""A concept carries addresses, never the utterance or tentative text."""

from types import SimpleNamespace as NS

import pytest
import torch

from natlife.gist import Gist
from natlife.joint_session import Notion, available, remember
from natlife.purpose import Sense
from natlife.purpose_session import witness


def make(rows=()):
    return NS(context=NS(day=82, turn=15), notions=rows)


def test_age_role_and_branch_for_concepts():
    items = [
        Notion(turn, time, role, "request")
        for turn, time, role in (
            (1, 490, "cat"),
            (2, 490, "cat"),
            (3, 280, "cat"),
            (7, 1001, "cat"),
            (12, 800, "none"),
            (15, 999, "cat"),
        )
    ]
    flow = make(items)
    assert available(flow, 82, 15, "cat", 1000) == (items[1], items[5])
    assert not available(flow, 83, 15, "cat", 1000)
    assert not available(flow, 82, 14, "cat", 1000)


def test_sources_and_private_text_boundary():
    reply = dict(
        style="purpose",
        text="speculation",
        sources=[3, None, 9, 9, 61, -4, True],
        operation=dict(update="withdraw", why="meaning"),
    )
    c = NS(turn=16, active_role="none")
    ctx = NS(mood="anxious", topic=None)
    rows = remember(make(), 82, c, reply, ctx, 19)
    assert rows[0].witnesses == (3, 9, 16)
    assert rows[0].amended and rows[0].topic == "reason"
    assert "speculation" not in repr(rows)
    assert not remember(make(rows), 82, c, dict(reply, corrected=True), ctx, 19)


@pytest.mark.parametrize(
    "act,sure,accepted,prior,store",
    [
        ("state", True, True, False, True),
        ("state", False, True, False, False),
        ("state", True, False, False, False),
        ("guess", True, True, False, False),
        ("state", True, True, True, False),
    ],
)
def test_first_turn_testimony_is_bound_to_a_committed_new_task(act, sure, accepted, prior, store):
    c = NS(system=NS(purpose=NS(read=lambda *_: Sense(act, "meaning", "none", 0.999, sure))))
    op = dict(recognized=True, committed=accepted, prior=prior)
    witness(c, NS(operation=op), "opaque")
    assert ("testimony" in op) == store
    assert not op.get("executed")


def test_gist_reads_only_shared_witness_links(monkeypatch):
    net = Gist()

    def inspect(ids, features, links, mask):
        assert links.tolist() == [[[0, 1, 0], [1, 0, 0], [0, 0, 0]]]
        assert features.shape == (1, 3, 4) and mask.shape == (1, 3)
        return torch.tensor([[1.0, 3.0, 2.0]]), links

    monkeypatch.setattr(net, "forward", inspect)
    rows = [Notion(i, 0, "none", "request", witnesses=w) for i, w in enumerate([(1,), (1, 2), (3,)], 1)]
    assert net.select(rows, 3) == tuple(rows[1:])

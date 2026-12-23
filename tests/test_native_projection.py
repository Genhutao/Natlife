from types import SimpleNamespace

import pytest
import torch
from torch import nn

from natlife.native_binding import Proposal
from natlife.native_projection import (
    ExperienceAdapter,
    LexicalProjection,
    projected_head,
)


class Lexicon:
    vocab_size = 256

    def encode(self, text, allow_special):
        assert not allow_special
        return list(text.encode())


class Writer:
    @staticmethod
    def propose(fields):
        return tuple(Proposal(kind, "where", cue, "", value, 1.0) for kind, cue, value in fields)


def model(limit=5):
    return ExperienceAdapter(Writer(), LexicalProjection(Lexicon(), 0), short=limit, long=2)


def ask(m, cue, day, without=""):
    actual = m.recall([("read", cue, "")], day, without=without)
    if actual is None:
        return None
    ids = m.codebook(actual).argmax(-1).tolist()
    return bytes(ids[: ids.index(0)]).decode(), actual.sources, actual.consolidated


def test_memory_requires_evidence_over_multiple_days():
    m = model()
    for i in range(5):
        m.observe([("write", "x", "aaa")], 1, i + 1)
    size = m.dynamic_parameters
    assert size and len(m.durable) == 0 and len(m.recent) == 1
    assert ask(m, "x", 2) == ("aaa", (1,), False)
    assert ask(m, "x", 2, "recent") is None
    m.observe([("write", "x", "aaa")], 3, 6)
    m.observe([("write", "x", "aaa")], 5, 7)
    assert m.dynamic_parameters == 2 * size
    assert ask(m, "x", 29) == ("aaa", (1, 6, 7), True)
    assert ask(m, "x", 29, "durable") is None
    assert ask(m, "x", 29, "subject") is None
    assert ask(m, "x", 29, "all") is None
    assert ask(m, "x", 250) is None and m.dynamic_parameters == 0


def test_correction_replaces_a_consolidated_association_without_damaging_neighbors():
    m = model()
    for d in (1, 3, 5):
        m.observe([("write", "sky", "old"), ("write", "sea", "blue")], d, d)
    assert len(m.durable) == 2
    m.observe([("write", "sky", "new")], 6, 6)
    assert ask(m, "sky", 6) == ("new", (6,), False)
    assert ask(m, "sky", 6, "recent") is None
    assert ask(m, "sea", 6, "recent") == ("blue", (1, 3, 5), True)
    assert ask(m, "sky", 30) is None
    assert ask(m, "sea", 30) == ("blue", (1, 3, 5), True)
    with pytest.raises(ValueError):
        ask(m, "sky", 29)
    with pytest.raises(ValueError):
        m.observe([("write", "sky", "bad")], 31, 6)
    assert m.day == 30


def test_single_experience_fades_and_capacity_is_bounded():
    m = model(2)
    for i, k in enumerate(["a", "b", "c"], 1):
        m.observe([("write", k, "letter")], i, i)
    assert len(m.recent) == 2 and ask(m, "a", 3) is None
    assert ask(m, "b", 3)[0] == "letter"
    assert ask(m, "c", 27) is None
    assert m.dynamic_parameters == 0


def test_projection_is_local_to_one_decode_and_leaves_weights_alone():
    m = model()
    m.observe([("write", "a", "z")], 1, 1)
    r = m.recall([("read", "a", "")], 1)
    net = SimpleNamespace(lm_head=nn.Linear(32, 256, bias=False))
    x = torch.zeros(1, 3, 32)
    original = net.lm_head(x)
    with pytest.raises(RuntimeError), projected_head(net, m.codebook, r):
        first = net.lm_head(x)
        assert int(first[0, -1].argmax()) == ord("z")
        assert int(net.lm_head(x)[0, -1].argmax()) == 0
        torch.testing.assert_close(original[:, :-1], first[:, :-1])
        raise RuntimeError("abort")
    torch.testing.assert_close(net.lm_head(x), original)

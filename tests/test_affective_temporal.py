from types import SimpleNamespace

import torch

from natlife.affective_memory import FEELINGS, AffectState, N
from natlife.affective_temporal import answer, signature, track


def shift(previous, i, a, b, changes, key=b"", day=1):
    one = torch.zeros(1, 2 * N + 3)
    one[0, [FEELINGS.index(a), N + FEELINGS.index(b), 2 * N]] = 1
    cites = tuple(
        (i,) if move == "current" else previous.citations[k] if previous and move == "retain" else ()
        for k, move in enumerate(changes)
    ) + ((),)
    state = AffectState(one, cites, tuple(v[-1] if v else 0 for v in cites), day, i)
    return track(previous, state, SimpleNamespace(change=changes), key)


def test_different_people_do_not_inherit_emotions_or_traces():
    p = shift(None, 1, "sad", "angry", ("current", "current"), b"a")
    n = shift(p, 3, "happy", "angry", ("current", "retain"))
    assert answer(n, "delta", b"") == ("delta_self", "sad", "happy", (1, 3))
    assert answer(n, "prior_self", b"")[1:] == ("sad", "unknown", (1, 3))
    assert answer(n, "present_peer", b"a") is None
    assert answer(n, "present_peer", b"b")[0] == "unbound"
    assert answer(n, "present_peer", None)[0] == "unbound"
    other = shift(n, 4, "happy", "lonely", ("retain", "current"), b"b")
    assert other.identity == b"b" and other.prior[1] is None
    two = shift(other, 5, "sad", "nervous", ("current", "current"), b"b")
    assert answer(two, "delta", b"") == ("delta_both", "unknown", "unknown", (3, 4, 5))
    assert answer(two, "prior_peer", b"b") == ("prior_peer", "lonely", "unknown", (4, 5))
    assert answer(two, "prior_peer", b"a")[0] == "unbound"
    assert answer(two, "invite", b"")[-1] == ()


def test_change_expires_and_an_unresolved_span_is_not_a_pronoun():
    p = shift(None, 1, "sad", "angry", ("current", "current"), b"a")
    p = shift(p, 2, "sad", "happy", ("retain", "current"), b"a")
    n = shift(p, 8, "happy", "angry", ("current", "current"), b"a")
    assert answer(n, "delta", b"")[0] == "unknown"
    n = shift(p, 3, "happy", "angry", ("current", "current"), b"a", day=2)
    assert answer(n, "delta", b"")[0] == "unknown"

    def one(i):
        return torch.nn.functional.one_hot(torch.tensor([i]), 6).float() * 12

    assert signature("张林开心", (one(0), one(0))) == b""
    assert signature("张林开心", (one(0), one(2))) is None
    assert signature("张林开心", (one(1), one(2))) == signature("问张林呢", (one(2), one(3)))

"""Dataset invariants for the literal-vs-report exercise. No checkpoints required."""

from random import Random

from natlife.timeline import symbols
from natlife.verbatim import ACTS, LIMIT
from natlife.verbatim_contrast import contrast, examples
from natlife.verbatim_contrast_audit import COPY, FACTS, REPRODUCTION, stream


def test_payload_changes_roles_without_changing_its_characters():
    r = Random(102)
    for _ in range(180):
        plain, explicit, echo = contrast(r)
        text, tape, act, a, b = plain
        assert ACTS[act] == "ordinary" and a == b == -1
        copy, prior, act, start, end = explicit
        assert ACTS[act] == "span" and 0 <= start <= end < len(copy)
        assert copy[start : end + 1] == text and prior == tape and text == echo[0]
        assert ACTS[echo[2]] == "echo" and sum(echo[1][-2:]) == 1
        assert tape[-2:] == [0, 0]
        assert not set(REPRODUCTION).intersection((text, copy))
        for s in (text, copy):
            assert 0 < len(tuple(symbols(s))) <= LIMIT


def test_positions_are_inclusive_and_replay_is_available():
    r = Random(499)
    all_acts = set()
    for _ in range(32):
        batch = examples(r)
        assert len(batch) == 32
        for text, tape, act, left, right in batch:
            assert 0 < len(tuple(symbols(text))) <= LIMIT
            assert len(tape) == 5
            all_acts.add(ACTS[act])
            if ACTS[act] == "span":
                assert 0 <= left <= right < len(text)
            else:
                assert (left, right) == (-1, -1)
    assert not set(ACTS) - all_acts


def test_counterfactual_audit_is_disjoint_from_diagnostics():
    groups = list(stream())
    assert len(set(x for _, x, _ in groups)) == len(groups)
    assert len(groups) >= len(FACTS) * len(COPY)
    for _, text, copy in groups:
        assert text not in REPRODUCTION and text in copy
        assert 0 < len(tuple(symbols(copy))) <= LIMIT

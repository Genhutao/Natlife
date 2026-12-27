from random import Random

from natlife.listening import EVENTS
from natlife.listening_course import norm
from natlife.listening_spoken import ALTERNATIVES, sayings


def test_contrast_siblings_and_reversals_are_auditable():
    outcomes = {k for a, b, *_ in ALTERNATIVES for k in (a, b)}
    assert outcomes <= set(EVENTS)
    seen = set()
    rng = Random(1462348)
    for _ in range(800):
        data = list(sayings(rng))
        a, b = data[0][1], data[1][1]
        assert a != b
        assert [k for _, k in data[:5]] == [a, b, a, b, a]
        assert tuple(k for _, k in data[-2:]) == ("cancel", "other")
        assert all(0 < len(t) <= 94 and norm(t) for t, _ in data)
        seen.add((a, b))
    assert seen == {item for a, b, *_ in ALTERNATIVES for item in [(a, b), (b, a)]}

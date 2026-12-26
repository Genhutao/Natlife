from random import Random

from natlife.day_transfer import sample, scenario
from natlife.native_trace_fit import fingerprint


def test_paired_acts():
    r = Random(3141)
    for _ in range(250):
        rows = scenario(r)
        assert [x.intent for x in rows] == ["event"] * 2 + ["withdraw"] * 2 + ["skip"] * 4
        for a, b in zip(rows[::2], rows[1::2], strict=True):
            assert b.text.endswith(a.text)
        assert rows[0].answer and rows[2].answer == rows[0].answer


def test_reserve_both_calendar_forms():
    avoid = {fingerprint(scenario(Random(10))[1].text)}
    assert not avoid.intersection(fingerprint(x.text) for x in sample(Random(10), avoid))

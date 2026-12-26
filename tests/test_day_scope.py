from random import Random

from natlife.day_scope import paired


def test_calendar_prefix_does_not_change_speech_act_or_arguments():
    r = Random(110993)
    modes = set()
    for _ in range(420):
        raw, dated = paired(r)
        modes.add(raw.intent)
        assert raw.intent == dated.intent and dated.text.endswith(raw.text)
        assert raw.fields[0] == dated.fields[0]
        for (a, b), (p, q) in zip(raw.spans[:3], dated.spans[:3], strict=True):
            assert raw.text[max(0, a - 1) : b] == dated.text[max(0, p - 1) : q]
    assert modes == {"skip", "event", "withdraw"}

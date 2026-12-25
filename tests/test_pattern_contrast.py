from collections import Counter
from random import Random

from natlife.native_pattern_compete import contrasts, metrics
from natlife.native_pattern_contrast import contrast
from natlife.native_pattern_data import RELATIONS
from natlife.native_trace import FIELDS
from natlife.visit_course import UNCERTAIN


def test_paired_outcomes_are_write_opposites():
    r = Random(6389)
    for k in range(5):
        for _ in range(200):
            active, counter = contrast(r, k)
            assert active.intent == "event" and counter.intent == "skip"
            assert active.text != counter.text
            assert active.fields[0] == FIELDS.index(RELATIONS[k])
            assert active.spans[0] == (0, 0) if k == 4 else active.spans[0] != (0, 0)
            assert (active.spans[1] != (0, 0)) == (k == 3)
            a, b = active.spans[2]
            assert active.text[a - 1 : b] == active.answer
            for j in (3, 4):
                a, b = active.spans[j]
                assert active.text[a - 1 : b].isdigit()
                assert active.text[a - 1 : b] == counter.text[a - 1 : b]
            assert not any(x or y for x, y in counter.spans)


def test_pairs_change_evidence_not_the_question_or_last_line():
    pairs = list(contrasts())
    assert len(pairs) == 40
    assert set(Counter(t for _, _, t, _, _ in pairs).values()) == {10}
    assert len(set(x for x, _, _, _, _ in pairs)) == 10
    for _, _, task, q, ((a, x), (b, y)) in pairs:
        assert q and len(a) == len(b) and a != b and a[-1] == b[-1] and x != y
        if task in ("same_day", "distractor"):
            assert y == UNCERTAIN
            assert a[:1] == b[:1] and a[2:] == b[2:] and a[1] != b[1]
            if task == "same_day":
                assert a[1].split("，", 1)[1] == b[1].split("，", 1)[1]
        else:
            assert UNCERTAIN not in (x, y)


def test_constant_baseline_cannot_pass_pair_metric():
    rows = [dict(sides=[dict(output="甲", blank=UNCERTAIN, expected=x) for x in ("甲", UNCERTAIN)])]
    m = metrics(rows)
    assert m["known_correct"] == 1 and m["missing_correct"] == 0
    assert m["blank"] == m["correct"] == 1
    assert m["both"] == m["changed"] == 0

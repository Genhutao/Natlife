from random import Random

from natlife.native_discourse_data import KINDS, complex_fact, contrastive
from natlife.native_trace_fit import labels


def test_discourse_training_is_grounded_in_each_sentence():
    r = Random(983164)
    for k in KINDS:
        for _ in range(400):
            event, query = complex_fact(r, k)
            assert labels(event)[0] == 2 and labels(query)[0] == 1
            assert query[1][0][:-1] == event[1][0][:-1]
            for rel, key, qual, value in event[1]:
                assert value and value in event[0] and key in event[0] and qual in event[0]
            if k == "two":
                assert event[1][0][1] != event[1][1][1] and event[1][0][-1] != event[1][1][-1]
            if k == "linked":
                assert event[1][0][1] != event[1][1][1] and event[1][0][-1] == event[1][1][-1]


def test_sentence_under_a_different_operator_is_not_a_write():
    r = Random(58912)
    for _ in range(36):
        rows = contrastive(r)
        assert len(rows) == 13
        for (truth, _), negative in zip(rows[:8], (x for pair in rows[8:12] for x in pair), strict=True):
            assert truth[0].rstrip("。！啊呀呢嘛～") in negative[0]
            assert not any(labels(negative))
        assert all(not any(labels(x)) for x in rows[-1])

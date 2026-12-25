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


def test_rehearsal_pairs_change_only_the_target_or_surface():
    from natlife.native_pattern_rehearse import packet

    r = Random(17931)
    labels = (
        "【人】用【甲】解压",
        "【人】喜欢【甲】",
        "【人】说【甲】不费劲",
        "【人】在【甲】找到【物】",
        "【甲】听完我的话",
    )
    data = {(k, "event"): [s] for k, s in enumerate(labels)}
    for topic in range(5):
        for _ in range(50):
            a, b, negative, c = packet(r, topic, data)
            assert a.intent == b.intent == c.intent == "event"
            assert a.answer == b.answer and a.answer != c.answer
            assert negative.intent == "skip"

            def extract(row, slot):
                i, j = row.spans[slot]
                return row.text[i - 1 : j] if i else ""

            assert extract(a, 4) != extract(b, 4)
            for i in (0, 1):
                assert extract(a, i) == extract(b, i) == extract(c, i)
            assert extract(a, 2) == a.answer
            assert extract(c, 2) == c.answer


def test_value_alignment_backpropagates_through_both_boundaries():
    from types import SimpleNamespace

    import torch

    from natlife.native_pattern_rehearse import rehearsal
    from natlife.native_trace import DIM, SLOTS, STEPS, Trace, batch

    class Tokenizer:
        _chunk_cache = {}
        _id_to_bytes = tuple(bytes([i]) for i in range(128))

        def encode(self, s, allow_special=False):
            return [ord(c) for c in s]

    # Tiny character stream uses the same Input and tied value projection as training.
    class Vectors:
        vectors = torch.randn(128, DIM, generator=torch.Generator().manual_seed(391))
        values = Trace.values

    item = batch(Tokenizer(), ["abcd", "axcd", "zzzz", "abcx"] * 4)
    rows = [SimpleNamespace(spans=((0, 0), (0, 0), (2, 3), (0, 0), (0, 0), (0, 0))) for _ in range(16)]
    spans = torch.zeros(16, SLOTS, 3, 2, 5, requires_grad=True)
    cost = rehearsal(Vectors(), item, SimpleNamespace(spans=spans), rows)
    cost.backward()
    assert STEPS > 2 and cost.isfinite() and cost > 0
    assert torch.isfinite(spans.grad).all()
    assert (spans.grad[:, 0, 2].abs().sum((0, 2)) > 0).all()
    assert spans.grad[:, 1].abs().sum() == 0

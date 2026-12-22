from collections import Counter
from random import Random

import pytest
import torch

from natlife.concept_train import ROOT
from natlife.outcome_course import Example
from natlife.outcome_dev import examples, grade
from natlife.outcome_language import ASPECTS, MAX_TEXT, Event, Reader, decode
from natlife.outcome_observed import account, activities, spoken
from natlife.outcome_observed_audit import failure_kind, passages, probes
from natlife.outcome_observed_dialogue import SETTINGS, conversation, feedback_examples, transfer
from natlife.outcome_observed_edges import edges, refill
from natlife.outcome_observed_scope import narrated


@pytest.mark.parametrize("course", [spoken, narrated, edges])
def test_training_examples_are_single_messages_with_consistent_boundaries(course):
    rng = Random(516334)
    labels = Counter()
    # Basis questions are rare in the replayed curriculum. Cover more than a short batch.
    for _ in range(16384):
        row = course(rng)
        assert 0 < len(row.text) <= MAX_TEXT
        labels[row.action] += 1
        if row.action == "other":
            assert row == Example(row.text)
            continue
        fields = decode(row.text, row.spans)
        assert fields is not None
        assert Event(row.action, row.aspect, row.reward, *fields).valid()
    assert set(labels) == {"other", "observe", "feedback", "basis", "recommend", "compare"}


def test_outcome_sign_does_not_determine_speaker_or_fields():
    rng = Random(520540)
    roles = Counter()
    for _ in range(512):
        c, a, b = activities(rng)
        assert len({c, a, b}) == 3
        state = rng.getstate()
        good = account(rng, c, a, 3, 0, "挺快乐")
        rng.setstate(state)
        bad = account(rng, c, a, 3, 1, "不快乐")
        assert good.text.replace("挺快乐", "不快乐") == bad.text
        assert good.action == bad.action
        roles[good.action] += 1
        if good.action == "observe":
            assert good.aspect == bad.aspect == ASPECTS[3]
            assert (good.reward, bad.reward) == ("good", "bad")
            assert decode(good.text, good.spans) == decode(bad.text, bad.spans) == (c, a, "")
        else:
            assert (good, bad) == (Example(good.text), Example(bad.text))
    assert set(roles) == {"other", "observe"}


def test_probes_are_balanced_and_distinct_from_original_histories():
    labels = Counter()
    lines = set()
    for group, row in probes():
        assert row.text not in lines
        lines.add(row.text)
        labels[group] += 1
        if group in {"plain", "preface", "polarity"}:
            assert row.action == "observe"
        else:
            assert row == Example(row.text)
    assert len(labels) == 13 and set(labels.values()) == {128}
    for shifted in (False, True):
        for seq, _, _ in passages(shifted):
            assert all(line not in lines for _, line, _ in seq)


def test_wrong_answer_is_never_counted_as_an_exact_write():
    expected = Event("observe", "time", "good", "做饭", "煮面")
    assert failure_kind(expected, None) == "not_written"
    assert failure_kind(expected, Event("feedback", "time", "good")) == "action"
    assert failure_kind(expected, Event("observe", "mood", "good", "做饭", "煮面")) == "aspect"
    assert failure_kind(expected, Event("observe", "time", "bad", "做饭", "煮面")) == "polarity"
    assert failure_kind(expected, Event("observe", "time", "good", "做饭", "煮")) == "boundary"
    assert failure_kind(expected, expected) == "correct"


def test_held_out_dialogues_keep_questions_fixed_and_swap_only_results():
    for task in SETTINGS:
        before = conversation(task, False)
        after = conversation(task, True)
        assert len(before) == len(after) == 22
        for one, two in zip(before, after, strict=True):
            assert one.status == two.status
            if one.status in {"trial", "learned", "duplicate"}:
                assert one.event.strategy == two.event.strategy
                assert one.event.aspect == two.event.aspect
                assert one.event.reward != two.event.reward
            else:
                assert one.text == two.text
            if one.status == "recommend":
                assert len(one.sources) == 6
                assert one.sources == two.sources
                assert one.answer != two.answer
                for records, expected in ((before, one), (after, two)):
                    examples = [records[i - 1] for i in expected.sources]
                    assert len({row.day for row in examples}) == 3
                    assert all(row.event.aspect == expected.event.aspect for row in examples)
                    assert all(
                        (row.event.strategy == expected.answer) == (row.event.reward == "good")
                        for row in examples
                    )


def test_refill_retains_all_nonspan_text_and_role_order():
    def context(row):
        positions = sorted((row.spans[i], row.spans[i + 1], i) for i in (0, 2, 4) if row.spans[i])
        text = ""
        prev = 0
        for a, b, k in positions:
            text += row.text[prev : a - 1] + "CAB"[k // 2]
            prev = b
        return text + row.text[prev:]

    r = Random(81921)
    for _ in range(128):
        orig = narrated(r)
        updated = refill(orig, r)
        assert context(updated) == context(orig)
        assert updated.labels()[:3] == orig.labels()[:3]
        if orig.action == "other":
            assert updated == orig


def test_transfer_requires_two_independent_three_day_sequences_per_pair():
    streams = list(transfer())
    assert len(streams) == 64
    for (seq_a, a, changed_a), (seq_b, b, changed_b) in zip(
        streams[::2], streams[1::2], strict=True
    ):
        assert not changed_a and changed_b
        assert a != b and seq_a[6:] == seq_b[6:]
        assert [e.action for _, _, e in seq_a[6:]] == ["compare", "recommend"]
        for seq, winner in ((seq_a, a), (seq_b, b)):
            assert [d for d, _, _ in seq] == [1, 1, 2, 2, 3, 3, 4, 4]
            for d in (1, 2, 3):
                obs = [e for day, _, e in seq if d == day]
                assert {o.strategy for o in obs} == {a, b}
                assert all((o.reward == "good") == (o.strategy == winner) for o in obs)
            assert all(e.valid() and 0 < len(s) <= MAX_TEXT for _, s, e in seq)


def test_independent_followups_cover_each_sign_and_aspect():
    rows = list(feedback_examples())
    assert len(rows) == len({text for _, text, _ in rows}) == 112
    personal = Counter((e.aspect, e.reward) for kind, _, e in rows if kind == "self")
    assert personal == Counter(
        {(aspect, sign): 2 for aspect in ASPECTS for sign in ("good", "bad")}
    )
    assert all(e is None for kind, _, e in rows if kind != "self")


@pytest.mark.skipif(
    not (ROOT / "adapters/n1_outcome_observed_edges.pt").exists(),
    reason="Local training artifact required",
)
def test_local_reader_rejects_unconfirmed_writes_without_rejecting_all_observations():
    torch.set_num_threads(1)
    reader = Reader.load("n1_outcome_observed_edges")
    original, _ = grade(reader, examples(), confidence=0.96, span=0.8)
    extra, _ = grade(reader, probes(), confidence=0.96, span=0.8)
    assert original["other"]["miswrite"] == extra["other"]["miswrite"] == 0
    assert original["observe"]["miswrite"] == 0
    assert original["observe"]["exact"] > 278
    assert extra["polarity"]["miswrite"] == 0
    assert extra["polarity"]["exact"] > 89

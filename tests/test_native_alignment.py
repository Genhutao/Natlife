"""Check the v6 teaching and evaluation boundaries without loading adapters."""

import json
from collections import Counter
from random import Random

import torch

from natlife.native_alignment_data import KINDS, curriculum, variants
from natlife.native_alignment_fit import Alignment, exclusions, margin
from natlife.native_alignment_probe import (
    CARDS,
    DEPTHS,
    capacity_cases,
    extra_negatives,
    inputs,
    neighbours,
    seal,
)
from natlife.native_trace import CAP
from natlife.native_trace_fit import REPORT, fingerprint, labels


def test_every_generated_proposition_has_two_grounded_surfaces():
    r = Random(71072)
    for kind in KINDS:
        for mode in ("replace", "recue", "rephrase"):
            for _ in range(64):
                twins = variants(r, kind, mode)
                for (event, facts), (query, questions) in twins:
                    assert labels((event, facts))[0] == 2
                    assert labels((query, questions))[0] == 1
                    assert len(event) < CAP and len(query) < CAP
                    assert questions == ((*facts[0][:3], ""),)
                    assert all(word in event for fact in facts for word in fact[1:])
                    assert all(word in query for word in questions[0][1:])
                    if kind in ("route", "separate"):
                        assert len(facts) == 2 and facts[0][1] != facts[1][1]
                        assert (facts[0][3] == facts[1][3]) == (kind == "route")
                (e1, q1), (e2, q2) = twins
                if mode == "rephrase":
                    assert e1[1] == e2[1] and q1[1] == q2[1]
                elif mode == "replace":
                    assert q1 == q2 and e1[1][0][:3] == e2[1][0][:3]
                    assert e1[1][0][3] != e2[1][0][3]
                    assert e1[0].replace(e1[1][0][3], e2[1][0][3]) == e2[0]
                elif e1[1][0][1]:
                    assert e1[1][0][3] == e2[1][0][3]
                    assert q1[1] != q2[1]


def test_hypothesis_and_denial_rows_have_no_write_or_query_target():
    r = Random(6873)
    for _ in range(60):
        pairs = curriculum(r)
        assert len(pairs) == 16
        for event, question in pairs[-2:]:
            assert not any(labels(event)) and not any(labels(question))
            assert any(e[0].rstrip("。！啊呀呢嘛～") in event[0] for e, _ in pairs[:14])


def test_protected_inputs_never_cross_sides_or_enter_the_ledger():
    fitted = Alignment()
    protected = {fingerprint(s) for s in ("保留甲", "保留乙", "保留丙")}
    ledger = dict(event={fingerprint("以前")}, query={fingerprint("保留乙")})
    fitted.inherited = {k: protected.intersection(v) for k, v in ledger.items()}
    fitted.trained_events = ledger["event"].copy()
    samples = [
        (("保留甲。", ()), ("新的问题", ())),
        (("新的事件", ()), ("保留甲！", ())),
        (("以前", ()), ("保留乙", ())),
        (("保留丙", ()), ("保留乙", ())),
        (("可用的经历", ()), ("可用的提问", ())),
    ]
    # make_batch writes both hashes provisionally, after filtering events.
    for e, q in samples[1:3]:
        ledger["event"].add(fingerprint(e[0]))
        ledger["query"].add(fingerprint(q[0]))
    totals = Counter()
    assert fitted.filter_pairs(samples, protected, ledger, totals) == samples[-1:]
    assert totals["excluded"] == 4
    assert ledger["event"] == {fingerprint("以前"), fingerprint("可用的经历")}
    assert ledger["query"] == {fingerprint("保留乙"), fingerprint("可用的提问")}


def test_exclusions_cover_familiar_queries_distractors_and_controls():
    reference = json.loads((REPORT / "native_trace_probe_v5.json").read_text(encoding="utf8"))
    blocked = exclusions(reference)
    for group in reference["groups"].values():
        for row in group:
            assert fingerprint(row["question"]) in blocked
            assert all(fingerprint(e) in blocked for e in row["events"])
    assert all(fingerprint(e) in blocked for e in reference["distractors"])
    assert {fingerprint("我去哪找天平？"), fingerprint("我的爱好是什么？")} <= blocked


def test_margin_uses_the_best_non_target_even_when_gold_wins():
    scores = torch.tensor([[4., 3., 1.], [2., 0., 3.], [10., 2., 6.]], requires_grad=True)
    costs = margin(scores, torch.tensor([0, 1, 0]))
    torch.testing.assert_close(costs, torch.tensor([1.5, 5.5, 0.]))
    costs.sum().backward()
    torch.testing.assert_close(scores.grad, torch.tensor([[-1., 1., 0.], [0., -1., 1.], [0., 0., 0.]]))


def test_transfer_suite_is_disjoint_from_old_regression_and_fully_paired():
    reference = json.loads((REPORT / "native_trace_probe_v5.json").read_text(encoding="utf8"))
    assert not exclusions(reference).intersection(map(fingerprint, inputs()))
    assert len(list(inputs())) == len(set(map(fingerprint, inputs()))) == 592
    assert len(CARDS) == 24 and set(Counter(c[0] for c in CARDS).values()) == {2}
    assert len(list(neighbours())) == 12 and len(list(extra_negatives())) == 72
    assert all(len(s) < CAP for s in inputs())
    for _, frame, q, a, b in CARDS:
        assert frame.count("{}") == 1 and a != b and a not in q and b not in q
        assert a in frame.format(a) and b in frame.format(b)
    assert len(seal()) == 64


def test_capacity_stream_has_no_replacements_and_disjoint_absent_queries():
    events, absent = capacity_cases()
    assert len(events) == len({q for _, q, _ in events}) == DEPTHS[-1] == 192
    assert set(Counter(t for _, _, t in events).values()) == {12}
    assert len(set(absent)) == 16 and set(absent).isdisjoint(q for _, q, _ in events)
    assert all(t in event and t not in q for event, q, t in events)

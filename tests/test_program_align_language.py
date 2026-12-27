"""Tiny original teaching examples only. No scoring or program execution."""

from random import Random

import pytest
import torch

from natlife.program_align_language import Language, attach
from natlife.program_align_language_data import (
    groups,
    hide,
    hold_views,
    language,
    monitor,
    pretrain,
    tune,
)
from natlife.program_binder import pad
from natlife.program_reason_data import compile_course
from natlife.program_repair import Repairer, RepairWriter
from natlife.program_repair_data import _compact_vocabulary


@pytest.fixture
def mixed():
    torch.set_num_threads(1)
    torch.manual_seed(37)
    course = []
    for term, expr in (
        ("后继", "a + 1"),
        ("前驱", "a - 1"),
        ("两倍", "a * 2"),
        ("非负", "abs(a)"),
    ):
        for intro in ("计算", "返回", "需要得到", "请写程序求出"):
            course.append(
                (intro + term + "。", "def solve(a):\n    return " + expr, "synthetic")
            )
    data = compile_course(course, {})
    _compact_vocabulary(data)
    spec = data["spec"]
    concepts = data["stats"]["semantic_count"]
    net = Repairer(spec, [], concepts)
    writer = RepairWriter({**spec, "weights": net.state_dict()}, [], concepts)
    return data, writer


def test_mask_covers_previous_ngrams_and_keeps_padding():
    x = torch.tensor(
        [[[7, 8, 9, 10], [4, 5, 6, 0], [3, 2, 0, 0], [5, 0, 0, 0], [0, 0, 0, 0]]]
    )
    assert torch.equal(x, hide(x, span_rate=0, phrase_rate=0))
    masked = hide(x, span_rate=1, phrase_rate=0)
    assert masked[0, :, 0].tolist() == [7, 1, 1, 1, 0]
    assert masked[:, :, 1:].eq(0).all()
    assert x[0, 0, 1] == 8


def test_language_zero_is_parent_and_pads_are_inert(mixed):
    data, writer = mixed
    encoder = Language()
    x = pad([r[0][0] for r in data["rows"]])
    initial = writer.net.question(x)
    original = writer.net.engine.words(x)
    attach(writer, encoder)
    assert torch.equal(writer.net.engine.words(x), original)
    assert torch.equal(writer.net.question(x), initial)
    with pytest.raises(TypeError):
        attach(writer, encoder)
    with torch.no_grad():
        torch.nn.init.normal_(encoder.out[-1].weight, std=0.04)
    extended = torch.nn.functional.pad(x, (0, 0, 0, 5))
    a, b = writer.net.engine.words(x), writer.net.engine.words(extended)
    torch.testing.assert_close(a, b[:, : x.size(1)], rtol=2e-5, atol=1e-6)
    assert not b[:, x.size(1) :].any()
    assert torch.equal(language(writer.net, x, teacher=True)[0], initial)


def test_holdout_excludes_equivalent_vectors_and_is_reproducible(mixed):
    data, writer = mixed
    rows = data["rows"]
    for forms, *_ in rows:
        forms.append(forms[0].clone())
    chosen = hold_views(rows, 99, count=3)
    for forms, *_, i in chosen:
        assert not any(torch.equal(forms[0], other) for other in rows[i][0])
    attach(writer, Language())
    first = monitor(writer.net, chosen, 301)
    second = monitor(writer.net, chosen, 301)
    assert first == second and first["positions"] > first["forks"] > 0


def test_training_uses_only_language_parameters(mixed):
    data, writer = mixed
    encoder = Language()
    net = attach(writer, encoder).net
    rng = Random(12)
    samples = groups(data["rows"], 4, rng, hard=True)[0]
    opt = torch.optim.AdamW(encoder.parameters(), lr=0.002, foreach=False)
    frozen = net.engine.words.raw.weight.clone()
    before = encoder.out[-1].weight.detach().clone()
    for stage in ("pretrain", "causal"):
        opt.zero_grad(set_to_none=True)
        loss = (
            pretrain(net, data, samples, rng)
            if stage == "pretrain"
            else tune(net, samples, rng)
        )
        assert torch.isfinite(loss)
        loss.backward()
        assert all(
            p.grad is not None and torch.isfinite(p.grad).all()
            for p in encoder.parameters()
        )
        assert all(p.grad is None for p in net.parameters() if not p.requires_grad)
        opt.step()
    assert not torch.equal(before, encoder.out[-1].weight)
    assert torch.equal(frozen, net.engine.words.raw.weight)


def test_duplicate_vector_across_programs_is_never_selected(mixed):
    data, _ = mixed
    rows = data["rows"]
    shared = rows[0][0][0].clone()
    for forms, *_ in rows:
        forms.append(shared.clone())
    chosen = hold_views(rows, 73, count=3)
    for forms, *_ in chosen:
        assert not torch.equal(forms[0], shared)
        assert not any(torch.equal(forms[0], v) for r in rows for v in r[0])


def test_language_protocol_rejects_unrequested_suite_and_counts_losses():
    from natlife.program_align_language_run import compare, execute

    with pytest.raises(ValueError, match="development regressions"):
        execute("trial", "challenge", "seal")
    a = {"answer": "left", "passed": 4, "status": "small_cases_passed"}
    b = {"answer": "right", "passed": 0, "status": "wrong"}
    report = compare({"parent": [a, b], "language": [b, a]}, ["g", "h"])
    assert report["all"]["net"] == 0
    assert report["g"]["lost"] == report["h"]["gained"] == 1
    assert set(report["all"]["statuses"]) == {"parent", "language"}

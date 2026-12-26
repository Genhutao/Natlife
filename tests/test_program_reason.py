"""Synthetic tests for the semantic planner. No candidate execution."""

from __future__ import annotations

from random import Random

import pytest
import torch

from natlife import program_reason_run as run
from natlife.program_binder import pad, trace, vector
from natlife.program_reason import VARIANTS, Reasoner, ReasonWriter
from natlife.program_reason_course import held, plans, teaching_program, wording
from natlife.program_reason_data import batches, compile_course, semantic_witness
from natlife.program_reason_fit import transfer
from natlife.program_shape import ShapeBinder


@pytest.fixture
def tiny():
    torch.manual_seed(509)
    torch.set_num_threads(1)
    choices = list(plans(True))[::11]
    train = [
        (wording(key, i), teaching_program(key), "reason_course") for key in choices for i in (0, 1)
    ]
    data = compile_course(train, {"fixture": True})
    net = Reasoner(data["spec"], [], data["stats"]["semantic_count"])
    batch = next(batches(data, Random(51), len(choices), 2, 2))
    return data, net, batch


def test_each_held_tuple_has_known_operations_but_no_training_implementation():
    train = set(plans(True))
    reserve = set(plans(True, reserve=True))
    assert len(train) == 154 and len(reserve) == 26 and train.isdisjoint(reserve)
    for key in reserve:
        assert held(key)
        with pytest.raises(ValueError):
            teaching_program(key)
        assert all(any(other[i] == v for other in train) for i, v in enumerate(key))
    assert {wording(p, i) for p in train for i in range(3)}.isdisjoint(run.exercise_queries()[0])


def test_witness_distinguishes_return_dependencies_and_guard_op():
    source = """def solve(xs,k):
    total = 0
    for x in xs:
        if x > k:
            total += x
    return total"""

    def tags(s):
        return semantic_witness(trace(s)[0])

    original = tags(source)
    assert tags(source.replace("total", "acc")) == original
    assert tags(source.replace(" > ", " < ")) != original
    assert ("uses", "input.0", "Return") in original
    assert ("uses", "input.0", "Return") not in tags(source.replace("return total", "return k"))


def test_sibling_corruption_preserves_arity_and_diverges_from_clean_path(tiny):
    data, _, batch = tiny
    assert all(i not in group for i, group in enumerate(data["pairs"]))
    _, _, _, _, _, _, clean, noisy, errors = batch
    assert torch.equal(clean[:, 0, 0], noisy[:, 0, 0])
    assert 0 < errors.sum() < len(errors)
    for a, b, err in zip(clean, noisy, errors, strict=True):
        assert torch.equal(a[a[:, 0] != 0], b[b[:, 0] != 0]) == bool(not err)


def test_all_gradients_finite_and_semantic_paths_active(tiny):
    _, net, batch = tiny
    loss, counts = net.objective(*batch)
    loss.backward()
    assert torch.isfinite(loss)
    assert int(counts[0]) == int(batch[2].ne(0).sum())
    for name, p in net.named_parameters():
        assert p.grad is not None and p.grad.isfinite().all(), name
    for branch in (
        net.language,
        net.program,
        net.planner,
        net.agreement,
        net.action,
        net.meaning,
        net.engine.gru,
    ):
        assert sum(p.grad.abs().sum() for p in branch.parameters()) > 0


def test_draft_changes_revision_logits_without_leaking_future_decisions(tiny):
    _, net, (x, states, _, _, _, _, clean, wrong, _) = tiny
    net.eval()
    with torch.no_grad():
        enc = net.encode(x, mode="revision", draft=clean)
        changed = net.encode(x, mode="revision", draft=wrong)
        expected = net(enc, states)[0]
        assert not torch.allclose(net(changed, states)[0], expected)
        assert not torch.allclose(
            net(net.encode(x, mode="draft"), states)[0], net(net.encode(x, mode="plan_off"), states)[0]
        )
        late = states.clone()
        late[:, 10:] = 0
        assert torch.allclose(net(enc, late)[0][:, :10], expected[:, :10], atol=2e-5, rtol=2e-5)
        hidden = None
        pieces = []
        for step in states.split(1, dim=1):
            row, hidden = net(enc, step, hidden)
            pieces.append(row)
        assert torch.allclose(torch.cat(pieces, dim=1), expected, atol=2e-5, rtol=2e-5)


def test_padding_and_grammar_rollout_without_retained_course(tiny):
    data, net, batch = tiny
    net.eval()
    short = vector("求和", data["spec"]["vocab"])
    with torch.no_grad():
        assert torch.allclose(
            net.question(pad([short]))[0],
            net.question(pad([short, batch[0][0]]))[0],
            atol=2e-5,
            rtol=2e-5,
        )
    writer = ReasonWriter(
        dict(**data["spec"], weights=net.state_dict()), [], data["stats"]["semantic_count"]
    )
    assert writer.parse_draft("").tolist() == [[1, 0, 0, 0]]
    assert writer.generate([]) == []
    text = ["合成的未登录任务"]
    before = writer.generate(text, mode="draft")
    for branch in VARIANTS:
        rows = writer.generate(text, mode=branch)
        assert rows[0]["diag"]["mode"] == "program_reason_" + branch
    assert before == writer.generate(text, mode="draft")


def test_transfer_remaps_word_rows_by_identity_and_checks_action_prefix(tiny):
    data, _, _ = tiny
    spec = data["spec"]
    parent = ShapeBinder(spec, [2, 3])
    words = spec["vocab"].copy()
    a, b = list(words)[:2]
    words[a], words[b] = words[b], words[a]
    new = Reasoner(dict(spec, vocab=words), [2, 3], 32)
    package = dict(**spec, weights=parent.state_dict())
    assert transfer(new, dict(spec, vocab=words), package) == len(words)
    assert torch.equal(new.engine.words.weight[words[b]], parent.words.weight[spec["vocab"][b]])
    with pytest.raises(ValueError, match="grammar"):
        transfer(new, dict(spec, symbols=list(reversed(spec["symbols"]))), package)


def test_no_vectors_before_seal_and_no_branch_pooling(tmp_path, monkeypatch):
    monkeypatch.setattr(run, "path", lambda tag, suffix, folder=None: tmp_path / (tag + suffix))
    monkeypatch.setattr(run, "materials", lambda *args: {"fixture": True})

    def generate(tag, queries):
        return {
            v: [
                {
                    "answer": "",
                    "diag": {"mode": "program_reason_" + v},
                    "question_sha256": run.fingerprint(q),
                }
                for q in queries
            ]
            for v in VARIANTS
        }

    monkeypatch.setattr(run, "generate", generate)

    def denied(*a):
        pytest.fail("attempted to score an unsealed submission")

    monkeypatch.setattr(run, "assess", denied)
    args = ("tiny", "pilot", ["合成题面"], {}, "synthetic")
    with pytest.raises(FileNotFoundError):
        run.judge(*args, [], [])
    run.seal(*args)
    _, frozen = run.verify(*args, audit=True)
    assert list(frozen["answers"]) == list(VARIANTS)
    with pytest.raises(FileExistsError):
        run.seal(*args)
    with pytest.raises(ValueError, match="question drift"):
        run.verify("tiny", "pilot", ["changed"], {}, "synthetic")
    rows = {
        "revision": [{"answer": "A"}, {"answer": "B"}],
        "draft": [{"answer": "B"}, {"answer": "A"}],
        "plan_off": [{"answer": "B"}, {"answer": "B"}],
    }
    result = run.paired_effects(rows, ["g", "g"], lambda r: r["answer"] == "A")
    assert result["revision_vs_draft"]["g"] == {
        "total": 2,
        "changed": 2,
        "gained": 1,
        "lost": 1,
        "both": 0,
    }

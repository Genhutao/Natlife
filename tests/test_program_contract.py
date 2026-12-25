"""Synthetic-only tests. No generated program is executed."""

from __future__ import annotations

from random import Random

import pytest
import torch

from natlife import program_contract_fit as fit
from natlife import program_contract_run as run
from natlife.program_binder import trace
from natlife.program_binder_fit import prepare
from natlife.program_contract import ContractBinder, ContractWriter
from natlife.program_contract_labels import annotations, batches, course, kind, perturb
from natlife.program_contract_probe import compare, distance
from natlife.program_contract_state import Ledger
from natlife.program_shape import ShapeBinder, ShapeWriter
from natlife.typed_actions import ANY, INT, TEXT

SOURCE = """def solve(xs,k):
    total = 0
    for value in xs:
        if value > k:
            total += value
    return total"""
CLOSURE = """def solve(xs,k):
    def helper(t):
        return t + k
    return [helper(x) for x in xs]"""
SIGNATURE = ((("list", INT), INT), INT)
WIDTHS = [2, 3]


@pytest.fixture
def sample():
    torch.manual_seed(11)
    torch.set_num_threads(1)
    rows = [
        (f"{verb}整数序列，第{i}项。返回值。", s, "fixture")
        for i, s in enumerate(
            (SOURCE, SOURCE.replace(">", "<"), SOURCE.replace(" > ", " == "), CLOSURE)
        )
        for verb in ("求", "给定")
    ]
    info = {"sources": fit.metadata()}
    data = prepare(rows, info)
    assert len(data["rows"]) == 4
    sigs = {s: (SIGNATURE, "fixture") for _, s, _ in rows}
    sigs[CLOSURE] = ((SIGNATURE[0], ("list", INT)), "fixture")
    sup, stats = course(rows, data, sigs)
    assert stats["counts"]["typed_actions"] > 0
    spec = data["spec"]
    parent = ShapeBinder(spec, WIDTHS)
    net = ContractBinder(spec, WIDTHS)
    net.initialize(parent.state_dict())
    args, _ = next(batches(data, sup, 4, Random(44), 2, 2))
    return rows, data, sup, net, parent, args


def test_static_labels_align_with_new_and_iterated_variable():
    canonical, events, _ = trace(SOURCE)
    contract, kinds, alternative = annotations(canonical, SIGNATURE, events)
    assert contract[:3] == [2, kind(("list", INT)), kind(INT)]
    assert all(
        kinds[i] == kind(INT) for i, (_, _, act) in enumerate(events) if act == ("new",)
    )
    assert kind(ANY) == -1
    assert kind(("list", TEXT)) != kind(("list", ("tuple", INT, INT)))
    assert alternative and all(
        a[0] == "load" and a != events[i][2] for i, a in alternative.items()
    )


def test_parallel_ledger_overwrites_reads_and_resets_child_scope():
    keys = torch.tensor([[[1.0], [2.0], [3.0], [4.0], [5.0]]])
    carry = torch.tensor([[[9.0], [8.0]]])
    positions = torch.tensor([[1, -1, 0, 0, -1]])
    masks = torch.zeros(1, 5, 2, dtype=torch.bool)
    masks[0, 2, 1] = True
    actual = Ledger.scan(keys, carry, positions, masks)
    assert actual[0, :, :, 0].tolist() == [
        [9.0, 1.0],
        [9.0, 1.0],
        [3.0, 0.0],
        [4.0, 0.0],
        [4.0, 0.0],
    ]


def test_teacher_forcing_equal_to_recurrent_writer_and_causal(sample):
    _, _, _, net, parent, (x, state, *_) = sample
    net.eval()
    with torch.no_grad():
        enc = net.encode(x)
        expected, _ = net(enc, state)
        h = None
        chunks = []
        for step in state.split(1, dim=1):
            scores, h = net(enc, step, h)
            chunks.append(scores)
        assert torch.allclose(torch.cat(chunks, dim=1), expected, atol=3e-5, rtol=3e-5)
        broken = state.clone()
        broken[:, 7:] = 0
        changed = net(enc, broken)[0]
        assert torch.allclose(expected[:, :7], changed[:, :7], atol=3e-5, rtol=3e-5)
        net.use_memory = False
        assert not torch.allclose(expected, net(enc, state)[0])
        net.use_contract = False
        parent.eval()
        assert torch.equal(
            net(net.encode(x), state)[0], parent(parent.encode(x), state)[0]
        )


def test_only_controller_is_trainable_and_state_gradients_reach_definition_keys(sample):
    _, data, sup, net, _, args = sample
    loss, hits = net.supervised(*args)
    loss.backward()
    assert hits[0] == data["stats"]["positions"]
    assert torch.isfinite(loss)
    assert all(
        (p.grad is not None) == k.startswith("controller.")
        for k, p in net.named_parameters()
    )
    for layer in (
        net.controller.ledger.key,
        net.controller.ledger.query,
        net.controller.ledger.formal,
        net.controller.gru,
        net.controller.reader,
    ):
        assert sum(p.grad.abs().sum() for p in layer.parameters()) > 0
    ws = list(fit.warmup(net, data, sup, 1, Random(7)))
    assert ws[0]["type_known"] > 0
    js = list(fit.joint(net, data, sup, 2, 4, Random(5)))
    assert (
        js[-1]["positions"] == data["stats"]["positions"]
        and js[-1]["noisy_prefixes"] == 0
    )
    writer = ContractWriter(dict(**data["spec"], weights=net.state_dict()), WIDTHS)
    result = writer.generate(["给一个整数序列求和"])
    assert result[0]["diag"]["mode"] == "program_contract"


def test_noise_does_not_touch_cache_or_structural_columns(sample):
    _, data, sup, _, _, _ = sample
    state = data["rows"][0][1]
    old = state.clone()
    copy = state.clone().unsqueeze(0)
    n = perturb(copy, [sup[-1][0]], 1.0, Random(19))
    assert n > 0 and torch.equal(state, old)
    assert torch.equal(copy[0, :, 1:], old[:, 1:])
    for t in torch.nonzero(copy[0, :, 0] != old[:, 0]).flatten().tolist():
        original = data["spec"]["symbols"][old[t, 0]]
        alternate = data["spec"]["symbols"][copy[0, t, 0]]
        assert original[0] == alternate[0] == "load" and original != alternate


def test_synthetic_fit_save_reload_seal_and_drift(tmp_path, monkeypatch, sample):
    rows, data, _, _, parent, _ = sample

    def local(tag, suffix, folder=None):
        return tmp_path / (tag + suffix)

    info = data["manifest"]
    monkeypatch.setattr(fit, "path", local)
    monkeypatch.setattr(run, "path", local)
    monkeypatch.setattr(fit, "get_data", lambda: (data, "tiny"))
    monkeypatch.setattr(fit, "teaching", lambda: (rows, info, None))
    monkeypatch.setattr(fit, "fit_signatures", lambda t: {})
    monkeypatch.setattr(torch, "set_num_interop_threads", lambda n: None)
    report = {"manifest": info, "data_digest": "tiny", "factor_widths": WIDTHS}
    checkpoint = local("base", ".pt")
    fit.save_new(
        dict(**data["spec"], weights=parent.state_dict(), report=report), checkpoint
    )
    saved = dict(**report, sha256=fit.digest(checkpoint))
    previous = local("base", ".json")
    fit.commit(previous, saved)
    monkeypatch.setattr(fit, "parent", lambda tag: (checkpoint, previous, saved))
    fit.fit("tiny", epochs=1, warmup_epochs=1, batch=4, threads=1, seed=22)
    with pytest.raises(FileExistsError):
        fit.fit("tiny", epochs=1, warmup_epochs=1, batch=4, threads=1, seed=22)
    prompts = ["合成训练外描述"]
    run.seal("tiny", "development", prompts, info, "demo")
    _, archive = run.verify("tiny", "development", prompts, info, "demo", audit=True)
    assert list(archive["answers"]) == list(run.VARIANTS)
    with pytest.raises(ValueError, match="materials"):
        run.verify("tiny", "development", ["新题"], info, "demo")
    with pytest.raises(FileExistsError):
        run.seal("tiny", "development", prompts, info, "demo")


def test_disabling_all_is_identical_to_parent_and_ablations_are_not_pooled(sample):
    _, data, _, net, parent, _ = sample
    a = ContractWriter(
        dict(**data["spec"], weights=net.state_dict()), WIDTHS, "contract_off"
    )
    b = ShapeWriter(dict(**data["spec"], weights=parent.state_dict()), WIDTHS)
    assert (
        a.generate(["求整数序列中的极小值"])[0]["answer"]
        == b.generate(["求整数序列中的极小值"])[0]["answer"]
    )
    on = [{"answer": k} for k in "abac"]
    off = [{"answer": k} for k in "baac"]
    result = run.effect(on, off, ["group"] * 4, lambda row: row["answer"] == "a")
    assert result["group"] == {
        "total": 4,
        "gained": 1,
        "lost": 1,
        "changed": 2,
        "both": 1,
    }


def test_frozen_variants_must_exist_before_isolation(tmp_path, monkeypatch):
    # No challenge content, worker or execution needed. A fixture records the order.
    calls = []
    monkeypatch.setattr(
        run, "path", lambda tag, suffix, folder=None: tmp_path / (tag + suffix)
    )
    monkeypatch.setattr(run, "materials", lambda *args: {"exposure": run.hashed([])})
    monkeypatch.setattr(run, "exposure", lambda _: [])

    def predict(tag, variant, qs):
        calls.append(variant)
        return [
            {
                "answer": SOURCE,
                "diag": {"mode": "program_" + variant},
                "question_sha256": run.fingerprint(q),
            }
            for q in qs
        ]

    def suite(*args):
        assert calls[:3] == list(run.VARIANTS)
        calls.append("vectors")
        return [["synthetic"]]

    def isolated(outputs, *args):
        assert "vectors" in calls
        calls.append("mock")
        return [{"status": "wrong", "answer": SOURCE, "origin": {"overlap": True}}]

    monkeypatch.setattr(run, "predict", predict)
    monkeypatch.setattr(run.evaluation, "suite", suite)
    monkeypatch.setattr(run.evaluation, "reviewed", lambda *a: {"passed": 0})
    monkeypatch.setattr(run.base, "isolated", isolated)
    args = ("demo", "challenge", ["合成"], {}, "isolated-fixture")
    rows = [("求和", SOURCE, "synthetic")]
    with pytest.raises(FileNotFoundError):
        run.judge(*args, rows, {}, False)
    assert not calls
    run.seal(*args)
    run.judge(*args, rows, {}, False)
    assert calls.count("mock") == 3
    run.judge(*args, rows, {}, True)
    assert calls.count("mock") == 3


def test_probe_compares_multislot_questions_and_counts_insertion_cost(sample):
    _, data, _, net, parent, _ = sample
    cases = []
    for s in (SOURCE, SOURCE.replace(">", "<")):
        _, events, states = trace(s)
        cases.append(("给定整数列表和阈值，求和", events, states, SIGNATURE))
    for w in (
        ShapeWriter(dict(**data["spec"], weights=parent.state_dict()), WIDTHS),
        ContractWriter(dict(**data["spec"], weights=net.state_dict()), WIDTHS),
    ):
        stats = compare(w, cases, True)
        assert stats["coarse_known"] == 4 and stats["questions"] == 2
        assert stats["free_action_edits"] >= 0
    assert distance(["x", "y"], ["x", "z", "y"]) == 1

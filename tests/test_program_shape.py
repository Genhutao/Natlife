"""Small synthetic supervision, model and pre-execution archive tests. No candidate runs."""

from __future__ import annotations

from random import Random
from types import SimpleNamespace

import pytest
import torch

from natlife import program_shape_fit as fit
from natlife import program_shape_run as run
from natlife.program_binder import pad, vector
from natlife.program_binder_factors import FactoredBinder
from natlife.program_binder_fit import prepare, stream
from natlife.program_shape import ShapeBinder, ShapeWriter, positive_weights, shape_loss
from natlife.program_shape_labels import FIELDS, WIDTHS, abstract, type_bits
from natlife.typed_actions import ANY, INT, TEXT

LOOP = """def solve(records, k, unused):
    total = 0
    for left, right in records:
        if right > k:
            total += left
    return total"""
PAIR = ("list", ("tuple", INT, INT))
SIG = ((PAIR, INT, TEXT), INT)
WIDTH = [2, 3]


def test_dependency_roles_keep_parameter_identity_across_renaming():
    row = abstract(LOOP, SIG)
    bits = dict(zip(FIELDS, row, strict=True))
    assert len(set(FIELDS)) == len(FIELDS) == sum(WIDTHS)
    assert row == abstract(
        LOOP.replace("records", "items").replace("total", "acc"), SIG
    )
    assert all(
        bits[k] == 1
        for k in (
            "arg0.iter",
            "arg0.row2",
            "arg0.unpack",
            "arg0.feeds_return",
            "arg1.number",
            "arg1.guard",
            "arg1.feeds_update",
            "arg1.feeds_return",
            "arg0.joint1",
            "arg1.joint0",
            "flow.AugAssign",
            "flow.If",
            "op.Gt",
            "result.number",
            "arg2.text",
        )
    )
    assert not bits["arg0.returned"] and not bits["arg2.feeds_return"]
    assert bits["arg3.present"] == 0 and bits["arg3.iter"] == -1
    with pytest.raises(ValueError, match="formal"):
        abstract(LOOP, ((PAIR,), INT))


def test_mutation_and_nested_length():
    source = """def solve(matrix, j):
    xs = []
    for row in matrix:
        xs.append(row[j])
    return xs"""
    bits = dict(
        zip(
            FIELDS,
            abstract(source, ((("list", ("list", INT)), INT), ("list", INT))),
            strict=True,
        )
    )
    assert bits["arg0.nested"] and bits["arg0.feeds_return"]
    assert bits["arg1.index"] and bits["arg1.feeds_return"] and bits["call.append"]
    assert bits["result.sequence"] and not bits["flow.nested_loop"]
    assert type_bits(ANY) == [-1] * 8
    assert type_bits(("list", ANY)) == [0, 0, 1, -1, -1, -1, -1, -1]


def test_unknown_labels_have_zero_gradient_and_known_labels_pass_numerical_check():
    y = torch.tensor([[1.0, 0.0, -1.0], [-1.0, -1.0, -1.0]], dtype=torch.double)
    x = torch.randn_like(y, requires_grad=True)
    weight = positive_weights(y)
    assert torch.autograd.gradcheck(lambda z: shape_loss(z, y, weight), (x,))
    shape_loss(x, y, weight).backward()
    assert x.grad[0, 0] < 0 and x.grad[0, 1] > 0
    assert x.grad[y.lt(0)].eq(0).all()


@pytest.fixture
def tiny():
    torch.manual_seed(413)
    torch.set_num_threads(1)
    rows = [
        (f"{form}两个数的{noun}", f"def solve(u,v):\n    return u {op} v", "sample")
        for noun, op in (("和", "+"), ("差", "-"), ("积", "*"), ("余数", "%"))
        for form in ("求", "返回")
    ]
    data = prepare(rows, {})
    sigs = {s: (((INT, INT), INT), "io") for _, s, _ in rows}
    truth, stats = fit.align(rows, data, sigs)
    assert stats["methods"] == {"io": 4}
    spec = data["spec"]
    parent = FactoredBinder(
        len(spec["vocab"]) + 2,
        len(spec["tags"]) + 1,
        spec["symbols"],
        spec["edges"],
        WIDTH,
    )
    net = ShapeBinder(spec, WIDTH)
    net.initialize_parent(parent.state_dict())
    return rows, data, truth, parent, net


def test_alignment_rejects_permuted_targets(tiny):
    rows, data, _, _, _ = tiny
    data["rows"][0][2][0] = 1
    with pytest.raises(ValueError, match="action sequence"):
        fit.align(rows, data, {})


def test_signatures_only_join_fit_subset(monkeypatch):
    samples = [("算一下", "program", "sample"), ("时间表", "schedule", "ordered")]

    def witnesses(rows):
        assert rows == samples[:1]
        yield "program", [([[1, 2], 4], 3), ([[4, 5], 7], 9)]

    monkeypatch.setattr(fit, "family_examples", witnesses)
    monkeypatch.setattr(
        fit,
        "corpus",
        lambda: ([("时间表", SimpleNamespace(arity=1, view="schedule"))], None),
    )
    sig = fit.fit_signatures(samples)
    assert sig["program"] == (((("list", INT), INT), INT), "io")
    assert sig["schedule"] == (((("list", ("tuple", INT, INT, INT)),), INT), "declared")


def test_parent_preserved_and_shapes_operate_at_zero_ordered_support(tiny):
    _, data, _, parent, net = tiny
    parent.eval()
    net.eval()
    x, _, states, *_ = next(stream(data, Random(4), 4, 1, 1))
    with torch.no_grad():
        for model in (parent, net):
            model.reader.heads[-1].weight[:2].zero_()
            model.reader.heads[-1].bias[:2].copy_(torch.tensor([1000.0, -1000.0]))
        original = parent(parent.encode(x), states)[0]
        assert torch.equal(original, net(net.encode(x), states)[0])
        net.shape.emit.weight.normal_(0, 0.1)
        net.shape.bind.weight.normal_(0, 0.1)
        conditioned = net(net.encode(x), states)[0]
        assert not torch.allclose(original, conditioned)
        without_local = net(net.encode(x), states, binding=False, attention=False)[0]
        assert torch.equal(
            without_local,
            parent(parent.encode(x), states, binding=False, attention=False)[0],
        )
        net.use_shapes = False
        assert torch.equal(original, net(net.encode(x), states)[0])
        assert net.shape.formal_columns.tolist() == [0, 1]


def test_end_to_end_tiny_joint_learning_and_causal_rollout(tiny):
    rows, data, truth, _, net = tiny
    net.train()
    rng = Random(84)
    positive = positive_weights(truth)
    first = next(fit.warmup(net.shape.reader, data, truth, positive, 1, rng))
    assert first["views"] == 20 and first["loss"] > 0
    history = list(fit.joint(net, data, truth, positive, 2, 4, rng))
    assert history[-1]["positions"] == data["stats"]["positions"]
    assert history[-1]["shape_loss"] > 0
    assert all(p.grad is None for p in net.reader.parameters())
    for layer in (
        net.shape.reader,
        net.shape.bind,
        net.shape.summary,
        net.shape.emit,
        net.shape.argument,
    ):
        assert sum(p.grad.abs().sum() for p in layer.parameters()) > 0
    net.eval()
    x, _, states, *_ = next(stream(data, Random(4), 4, 1, 1))
    with torch.inference_mode():
        enc = net.encode(x)
        expected, _ = net(enc, states)
        pieces, hidden = [], None
        for step in states.split(1, 1):
            chunk, hidden = net(enc, step, hidden)
            pieces.append(chunk)
        assert torch.allclose(torch.cat(pieces, dim=1), expected, atol=2e-5, rtol=2e-5)
        short = vector("和", data["spec"]["vocab"])
        assert torch.allclose(
            net.encode(pad([short]))[0][0],
            net.encode(pad([short, x[0]]))[0][0],
            atol=2e-5,
            rtol=2e-5,
        )
    w = ShapeWriter(dict(**data["spec"], weights=net.state_dict()), WIDTH)
    result = w.generate([q for q, _, _ in rows[:2]])
    assert len(result) == 2 and all(
        x["diag"]["mode"] == "program_shape" for x in result
    )
    assert w.generate([]) == []


def test_seal_queries_only_and_detects_drift(tmp_path, monkeypatch):
    monkeypatch.setattr(run, "path", lambda tag, suffix: tmp_path / (tag + suffix))
    monkeypatch.setattr(
        run, "manifest", lambda tag, cases, info: {"development": "hash"}
    )
    cases = [SimpleNamespace(question="题面", reference="hidden")]

    def predict(tag, variant, qs):
        assert qs == ["题面"]
        return [
            {
                "question_sha256": run.fingerprint(qs[0]),
                "answer": "",
                "diag": {"mode": "program_" + variant, "ended": False},
            }
        ]

    monkeypatch.setattr(run, "predict", predict)
    run.seal("tiny", cases, {})
    _, frozen = run.verify("tiny", cases, {}, regenerate=True)
    assert list(frozen["answers"]) == list(run.VARIANTS)
    with pytest.raises(FileExistsError):
        run.seal("tiny", cases, {})
    (tmp_path / "tiny_seal.json").write_text("{}", encoding="utf8")
    with pytest.raises((ValueError, KeyError)):
        run.verify("tiny", cases, {})


def test_fit_checkpoint_and_seal_roundtrip_on_synthetic_rows(
    tiny, tmp_path, monkeypatch
):
    rows, data, _, parent, _ = tiny
    info = {"sources": fit.metadata()}
    data["manifest"] = info

    def local(tag, suffix, folder=None):
        return tmp_path / (tag + suffix)

    monkeypatch.setattr(fit, "path", local)
    monkeypatch.setattr(run, "path", local)
    monkeypatch.setattr(fit, "parent_path", local)
    monkeypatch.setattr(fit, "get_data", lambda: (data, "synthetic"))
    monkeypatch.setattr(fit, "teaching", lambda: (rows, info, None))
    monkeypatch.setattr(fit, "fit_signatures", lambda samples: {})
    monkeypatch.setattr(torch, "set_num_interop_threads", lambda n: None)
    report = {
        "architecture": "factored",
        "tag": "b",
        "data_digest": "synthetic",
        "factor_widths": WIDTH,
        "extra_sources": {},
        "manifest": info,
    }
    fit.save_new(
        dict(**data["spec"], report=report, weights=parent.state_dict()),
        local("b", ".pt"),
    )
    fit.commit(
        local("b_training", ".json"),
        dict(**report, sha256=fit.digest(local("b", ".pt"))),
    )
    fit.fit("tiny", warmup_epochs=1, epochs=1, batch=4, threads=1, seed=11)
    with pytest.raises(FileExistsError):
        fit.fit("tiny", warmup_epochs=1, epochs=1, batch=4, threads=1, seed=11)
    cases = [
        run.base.Problem("有两个数，给出乘积", "unused", "fixture", "synthetic", 0)
    ]
    run.seal("tiny", cases, info)
    _, frozen = run.verify("tiny", cases, info, regenerate=True)
    assert len(frozen["answers"]["shape"]) == 1
    assert run.writer("tiny").net.use_shapes
    local("tiny", ".pt").write_bytes(b"damaged")
    with pytest.raises(ValueError, match="weight drift"):
        run.writer("tiny")


def test_shape_effect_counts_losses_and_gains_without_pooling():
    cases = [SimpleNamespace(group="mock") for i in range(3)]
    rows = {
        "shape": [{"answer": k} for k in "abz"],
        "shape_disabled": [{"answer": k} for k in "baz"],
    }
    details = {
        (i, k): {"status": "small_cases_passed" if k == "a" else "wrong"}
        for i in range(3)
        for k in "abz"
    }
    assert run.shape_effect(cases, rows, details)["mock"] == {
        "total": 3,
        "changed": 2,
        "lost": 1,
        "gained": 1,
    }


def test_generic_binder_loss_keeps_working(tiny):
    _, data, _, _, net = tiny
    args = next(stream(data, Random(4), 4, 1, 1))
    loss, counts = net.loss(*args)
    assert torch.isfinite(loss) and counts[1] == data["stats"]["positions"]

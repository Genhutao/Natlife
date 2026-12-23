"""Offline model tests. No candidate code is executed."""

import ast
from copy import deepcopy

import pytest
import torch

from natlife.program_actions import Invalid, encode, replay
from natlife.program_binder import Binder, Frames, Writer, pad, relative_names, sentence, trace, vector
from natlife.program_binder_fit import disagreements, path, prepare, stream
from natlife.program_binder_run import Problem, TrainingScreen, measure

SOURCES = (
    "def solve(xs):\n    total = 0\n    for x in xs:\n        total += x\n    return total",
    "def solve(xs):\n    total = 1\n    for x in xs:\n        total *= x\n    return total",
    "def solve(xs):\n    return sum(x * x for x in xs if x > 0)",
    "def solve(xs, k):\n    def helper(y):\n        return y + k\n    return [helper(x) for x in xs]",
)


@pytest.fixture(scope="module")
def tiny():
    from random import Random

    torch.manual_seed(109)
    torch.set_num_threads(1)
    data = prepare([
        (f"给整数序列 xs，{phrase}{i}", src, "training")
        for i, src in enumerate(SOURCES) for phrase in ("统计", "求")
    ], {})
    spec = data["spec"]
    model = Binder(len(spec["vocab"]) + 2, len(spec["tags"]) + 1, spec["symbols"], spec["edges"])
    batch = next(stream(data, Random(109), 4, 1, 2))
    return data, model, batch


def test_traces_match_grammar_and_replay():
    for src in SOURCES:
        canonical, events, states = trace(src)
        assert (canonical, tuple(events)) == encode(src)
        assert replay(events) == canonical
        assert len(states) == len(events)
        assert [s[0] for s in states] == [e[:2] for e in events]
    with pytest.raises(Invalid):
        trace("def solve(xs):\n    return unknown_value")


def test_identical_prefix_produces_identical_features():
    _, first, a = trace(SOURCES[0])
    _, other, b = trace(SOURCES[1])
    fork = next(i for i, (x, y) in enumerate(zip(first, other, strict=True)) if x != y)
    assert a[:fork + 1] == b[:fork + 1]


def test_binding_masks_and_frame_exit():
    states = []

    def policy(slot, tag, allowed):
        states.append(frames.states[-1])
        n = len(frames.events)
        action = events[n][2]
        if slot == "expr" and action[0] == "load":
            assert not allowed(("load", "v6_39"))
        return action

    _, events, expected = trace(SOURCES[3])
    frames = Frames(policy)
    frames.start()
    assert states == expected
    assert max(s[3] for s in states) == 2
    assert len(frames.frames) == 1
    assert not any(name.startswith(("a1_", "v1_")) for name in frames.live)


def test_relative_registers_are_distinct_when_in_scope():
    symbols = [(), (), ("load", "a0_0"), ("load", "v0_0"), ("write", "v0_0"), ("load", "v0_1")]
    indices, lookup = relative_names(symbols)
    assert indices == [2, 3, 4, 5]
    assert len(set(lookup[1, 2].tolist())) == 4
    assert lookup[1, 2, 1] == lookup[1, 3, 3]
    assert lookup[2, 2, 0] != lookup[1, 2, 0]


def test_prefix_forks_are_marked_on_all_descendants():
    seqs = [[1, 2, 3], [1, 2, 4], [1, 3, 3], [1, 3, 3]]
    assert disagreements(seqs) == [[1, 7, 7], [1, 7, 7], [1, 7, 1], [1, 7, 1]]


def test_text_renaming_preserves_operand_order():
    assert sentence("给定数组 xs，求 xs[i] - xs[j]") == sentence("给定数组 arr，求 arr[i] - arr[j]")
    assert sentence("xs[i] - xs[j]") != sentence("xs[j] - xs[i]")
    assert sentence("a[i] ≥ k") == sentence("b[i] 不小于 k")
    assert sentence("solve(a,b)") != sentence("solve(a)")


def test_training_gradients_and_prefix_step_equivalence(tiny):
    data, model, batch = tiny
    loss, stats = model.loss(*batch)
    loss.backward()
    assert torch.isfinite(loss)
    assert stats[1] == data["stats"]["positions"]
    assert all(p.grad is not None and p.grad.isfinite().all() for p in model.parameters())
    for layer in (model.query, model.relative, model.edges, model.gru, model.field):
        assert sum(float(p.grad.abs().sum()) for p in layer.parameters()) > 0
    model.eval()
    with torch.inference_mode():
        enc = model.encode(batch[0])
        out, _ = model(enc, batch[2])
        h = None
        rows = []
        for state in batch[2].split(1, dim=1):
            step, h = model(enc, state, h)
            rows.append(step)
        assert torch.allclose(out, torch.cat(rows, 1), atol=2e-5, rtol=2e-5)


def test_text_padding_and_grammar_generation(tiny):
    data, model, _ = tiny
    spec = data["spec"]
    a = vector("求和", spec["vocab"])
    b = vector("给整数序列 xs，统计可能的方案个数", spec["vocab"])
    model.eval()
    with torch.inference_mode():
        first = model.encode(pad([a]))[0]
        second = model.encode(pad([a, b]))[0]
    assert torch.allclose(first[0], second[0], atol=1e-5)
    package = dict(**spec, weights=deepcopy(model.state_dict()))
    net = Writer(package)
    assert net.generate([]) == []
    outputs = net.generate(["输入 xs", "求和", "输入 xs"])
    assert outputs[0] == outputs[2]
    for row in outputs:
        assert row["diag"]["steps"] <= 420
        if row["answer"]:
            assert ast.parse(row["answer"]).body[0].name == "solve"


def test_local_identifiers_and_literal_family_are_screened():
    screen = TrainingScreen([("求和", SOURCES[0], "fit")])
    altered = SOURCES[0].replace("total", "answer").replace("= 0", "= 5")
    assert screen.check("别的题", "别的题", altered)["same_erased_family"]
    assert screen.check("求和", "求和", SOURCES[2])["overlap"]
    assert not screen.check("别的题", "别的题", SOURCES[2])["overlap"]


def test_candidate_requires_both_novelty_and_completion():
    screen = TrainingScreen([("训练", SOURCES[0], "fit")])
    cases, rows = [], []
    for name in ("pilot_original", "pilot_reworded", "order_original", "order_rephrased"):
        c = Problem("求正数平方和", SOURCES[2], "held", name, 0)
        cases.append(c)
        rows.append(dict(
            answer=SOURCES[2], total=3, passed=3, status="small_cases_passed", static=True,
            origin=screen.check(c.question, c.question, SOURCES[2]), diag=dict(ended=name != "pilot_reworded"),
        ))
    report = measure(cases, rows, screen)
    assert report["pairs"]["historical"]["both"] == 1
    assert report["pairs"]["historical"]["both_novel"] == 0
    assert report["pairs"]["ordered"]["both_novel"] == 1


def test_path_rejects_overrides():
    with pytest.raises(ValueError):
        path("../wrong", ".json")


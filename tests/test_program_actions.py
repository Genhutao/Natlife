"""Static grammar and protocol checks. Model programs are never run in host Python."""

from copy import deepcopy

import pytest
import torch

from natlife.program_actions import Invalid, encode, replay
from natlife.program_actions_model import (
    MIN_SUPPORT,
    ORDERS,
    generate,
    normalize_rows,
    train,
)
from natlife.program_actions_run import SUITES, ScopeScreen, validate
from natlife.program_provenance import fingerprint


def test_names_follow_evaluation_order_and_lexical_scope():
    original = """def solve(a, b):
    x = a
    y = [x + b for x in x if x > 0]
    return sorted(y, key=lambda x: x + b)
"""
    renamed = """def solve(items, threshold):
    base = items
    result = [term + threshold for term in base if term > 0]
    return sorted(result, key=lambda value: value + threshold)
"""
    canonical, steps = encode(original)
    assert encode(renamed) == (canonical, steps)
    assert replay(steps) == canonical
    assert encode(canonical) == (canonical, steps)
    assert "for v1_0 in v0_0" in canonical
    assert "lambda a1_0: a1_0 + a0_1" in canonical


def test_nonlocal_updates_preserve_capture_and_do_not_leak_inner_slots():
    text = """def solve(values):
    score = 0
    def update(value):
        nonlocal score
        temp = value * value
        score += temp
    for x in values:
        update(x)
    return score
"""
    source, steps = encode(text)
    assert replay(steps) == source
    assert "nonlocal v0_0" in source
    with pytest.raises(Invalid):
        encode(text.replace("return score", "return temp"))


@pytest.mark.parametrize(
    "source",
    [
        "def solve(a):\n    x = x + 1\n    return x",
        "def solve(a):\n    x += 1\n    return x",
        "def solve(a):\n    if a:\n        b = a\n    return b",
        "def solve(a):\n    for b in a:\n        z = b\n    return z",
        "def solve(a):\n    return [x for x in a] + [x]",
        "def solve(a):\n    x = 1\n    x.append(a)\n    return x",
        "def solve(a):\n    return len(5)",
        "def solve(a):\n    return None[0]",
        "def solve(a):\n    return [a] - 2",
        "def solve(a):\n    import os\n    return a",
        "def solve(a):\n    return absent(a)",
        "def solve(a):\n    break\n    return a",
        "def solve(a):\n    def f():\n        b = a\n        a = 1\n        return b\n    return f()",
    ],
)
def test_invalid_local_flows_and_known_incompatible_shapes_are_denied(source):
    with pytest.raises(Invalid):
        encode(source)


def test_conditional_join_and_guarded_exit():
    text = """def solve(x):
    if x:
        n = 1
    else:
        n = 0
    if n:
        return 1
    else:
        result = n
    return result
"""
    code, events = encode(text)
    assert replay(events) == code
    assert code.count("v0_0 =") == 2


def test_operator_is_an_action_after_both_operands_and_tags_are_checked():
    code, steps = encode("def solve(x):\n    return x + 2")
    assert steps[-2] == ("math", "result", ("op", "Add"))
    assert replay(
        steps[:-2] + (("math", "result", ("op", "Sub")), steps[-1])
    ) == code.replace("+", "-")
    for bad in (steps[:-1], steps + steps, (steps[1], *steps[1:])):
        with pytest.raises(Invalid):
            replay(bad)


def test_scope_screen_catches_shadowing_and_renamed_copies():
    src = "def solve(a):\n    return [a for a in a]"
    ref = "def solve(x):\n    return [y for y in x]"
    screen = ScopeScreen([("one", src, "first")])
    result = screen.check("two", "two", ref)
    assert not result["exact"] and result["scoped_match"] and result["overlap"]
    assert screen.check("one", "three", "def solve(y):\n    return 5")["same_question"]
    rows, _ = normalize_rows([("one", src, "first"), ("two", ref, "second")])
    assert len(rows) == 1 and len(rows[0][-1]) == 2


def test_no_single_program_edges_or_prompt_lookup(monkeypatch):
    import natlife.program_actions_model as actions

    rows = [
        (f"return x {op} {n}", f"def solve(x):\n    return x {op} {n}", "fake")
        for op in ("+", "-")
        for n in (1, 2, 3)
    ]
    rows += [
        (f"variant {k}", "def solve(a):\n    return a * 90210", "unique")
        for k in range(7)
    ]
    model, stats = train(rows, capacity=96)
    assert stats["programs"] == 7
    assert all(
        n >= MIN_SUPPORT for options in model["table"].values() for _, _, n in options
    )
    assert max(len(key[2]) for key in model["table"]) <= max(ORDERS)
    assert not any("90210" in str(tok) or "Mult" in str(tok) for tok in model["tokens"])
    assert set(model) == {"orders", "table", "tokens", "mapping"}
    assert set(model["mapping"]) == {"weight", "coeff", "vocab"}
    assert torch.isfinite(model["mapping"]["coeff"]).all()
    monkeypatch.setattr(
        actions, "predict", lambda *_: pytest.fail("text path in ablation")
    )
    a, b = generate(model, ["left", "right"], conditioned=False, width=1)
    assert a["answer"] == b["answer"] and a["answer"]


def test_changed_manifest_submission_count_or_prompt_is_rejected():
    tasks = {name: [(name, None)] for name in SUITES}
    info = {"seed": 1}
    data = {
        "checkpoint": "fixed",
        "info": info,
        "architecture": {},
        "frozen": {
            name: [{"question_sha256": fingerprint(name), "answer": "", "diag": {}}]
            for name in tasks
        },
    }
    saved = {"info": info, "stats": {}}
    validate(data, info, tasks, saved, "fixed")
    changed = deepcopy(data)
    changed["frozen"]["challenge"][0]["question_sha256"] = "different"
    with pytest.raises(ValueError, match="changed prompts"):
        validate(changed, info, tasks, saved, "fixed")
    with pytest.raises(ValueError, match="training drift"):
        validate(data, {"seed": 2}, tasks, saved, "fixed")
    with pytest.raises(ValueError, match="wrong model"):
        validate(data, info, tasks, saved, "different")
    changed = deepcopy(data)
    changed["frozen"].pop("whole_family")
    with pytest.raises(ValueError, match="wrong model or suites"):
        validate(changed, info, tasks, saved, "fixed")

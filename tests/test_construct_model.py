"""Quality checks for the construction head, lexical masking and Python observations."""

import torch
from torch.nn import functional as F

from natlife.construct_decode import Draft, possible_line, substitutions
from natlife.construct_flow import read_before_write
from natlife.construct_model import Construction, bags, graphs
from natlife.construct_structure import RADIUS, ROLE, code_shape, neighborhoods, question_grams
from natlife.program_model import lex, vocabulary


def test_static_python_names_loops_and_closures():
    good = (
        "def solve(xs):\n"
        "    from math import floor\n"
        "    scale = 4\n"
        "    def inner(x):\n"
        "        return floor(x * scale)\n"
        "    return [inner(v) for v in xs if v]\n"
    )
    assert code_shape(good).valid and not read_before_write(good)
    assert code_shape("def solve(a):\n    return missing + a").unresolved == ("missing",)
    assert code_shape("def solve(a):\n    return i + sum(i for i in a)").unresolved == ("i",)
    # CPython rejects duplicate parameters during symbol-table construction.
    assert code_shape("def solve(a, a):\n    return a").errors == ("syntax",)
    assert "loop_exit" in code_shape("def solve(a):\n    break\n    return a").errors
    assert "no_exit" in code_shape("def solve(a):\n    def f():\n        return a").errors
    assert "syntax" in code_shape("def solve(x:\n    return 3").errors
    assert possible_line("def solve(a):", 4)
    assert not possible_line("def solve(a):", 0)
    assert not possible_line("def solve(a):\n    return a +", None)
    assert possible_line("def solve(a):\n    return a", None)


def test_initialization_and_local_scope():
    assert read_before_write("def solve(xs):\n    for x in xs:\n        total += x\n    return total") == ("total",)
    assert read_before_write("def solve(xs):\n    a = a + 1\n    return a") == ("a",)
    assert read_before_write("def solve(xs):\n    for x in x:\n        pass\n    return xs") == ("x",)
    assert not read_before_write("def solve(xs):\n    count = 0\n    count += len(xs)\n    return count")
    assert not read_before_write("def solve(x):\n    def f():\n        nonlocal x\n        x += 1\n    return x")


def test_binding_proposal_is_a_model_choice():
    original = "def solve(a, b):\n    return absent + absent"
    corrected = "def solve(a, b):\n    return b + b"
    words = vocabulary([original, corrected, corrected.replace(" b + b", " a + a")])
    index = {w: i for i, w in enumerate(words)}
    item = Draft(original, True, [index[t] for t in lex(original)], code_shape(original))
    scores = torch.zeros(len(item.shape.slots), len(words))
    scores[:, index[" b"]] = 20.
    edits = list(substitutions(item, scores.log_softmax(1), words, index))
    assert edits == [(corrected, "binding")]
    scores[:, index[" a"]] = 30.
    assert list(substitutions(item, scores.log_softmax(1), words, index))[0][0].endswith(" a + a")


def test_mask_is_local_and_loss_reaches_all_layers():
    torch.manual_seed(59)
    slots = [(2, "reference")]
    a = neighborhoods([11, 12, 7, 10], slots)
    b = neighborhoods([11, 12, 8, 10], slots)
    assert a == b and len(a[0]) == 2 * RADIUS + 1 and a[0][-1] == ROLE["reference"]
    net = Construction(64, 16, d=32)
    q = torch.randn(2, 64)
    grams = bags([question_grams("总和"), question_grams("乘积")])
    codes = graphs([code_shape("def solve(a):\n    return sum(a)").graph,
                    code_shape("def solve(a):\n    return a[0] * a[1]").graph])
    match, repair, count = net(q, grams, codes, torch.tensor([a, b]))
    truth = torch.tensor([0, 1])
    loss = F.cross_entropy(match, truth) + F.cross_entropy(repair[:, 0], truth) + F.cross_entropy(count, truth)
    loss.backward()
    assert all(p.grad is not None and p.grad.isfinite().all() for p in net.parameters())
    assert all(p.grad.count_nonzero() > 0 for p in (net.grams.weight, net.graph.weight, net.words.weight))


def test_projection_learns_local_words_without_storing_prompts_or_programs():
    from natlife.construct_projection import Projection, fit

    sources = ["def solve(a):\n    return a " + op + " " + str(k) for op in ("+", "-") for k in range(1, 7)]
    samples = [("请给这个数增加" + str(k + 1), program) for k, program in enumerate(sources[:6])]
    samples.extend(("请给这个数减少" + str(k + 1), program) for k, program in enumerate(sources[6:]))
    model = fit(samples)
    assert set(vars(model)) == {"input_vocab", "output_vocab", "input_scale", "output_scale", "weight", "factor"}
    assert max(len(gram) for gram in model.input_vocab) <= 4
    assert max(len(gram.split("\x1f")) for gram in model.output_vocab) <= 3
    assert not set(sources).intersection(model.output_vocab)
    restored = Projection(**vars(model))
    y = restored.encode(["增加七", "减少七"])
    scores = restored.compare(y, ["def solve(a):\n    return a + 7", "def solve(a):\n    return a - 7"])
    assert scores.argmax(1).tolist() == [0, 1]
    assert torch.equal(y, model.encode(["增加七", "减少七"]))

"""Small synthetic controls. These tests never execute an emitted program."""

import pytest
import torch

from natlife.construct_flow import read_before_write
from natlife.construct_structure import code_shape
from natlife.induction_codec import (
    MAX_PIECE,
    MIN_PROGRAMS,
    Codec,
    encode_arguments,
    pack,
    pad,
    signature,
)
from natlife.induction_decode import Population, clean, names_for
from natlife.induction_eval import compare
from natlife.induction_interface import InputRoles, batch, example, view
from natlife.induction_model import Induction
from natlife.induction_rank import FEATURES, fit
from natlife.induction_weave import restore_names, weave
from natlife.program_model import lex


def small():
    programs = [
        f"def solve(values):\n    total = sum(values) + {i}\n    return total" for i in range(13)
    ]
    sources = [encode_arguments(t) for t in programs]
    questions = [f"求这个列表的元素和再加{i}" for i in range(len(sources))]
    codec = Codec.fit(questions, sources)
    return codec, sources, questions


def test_compressed_fragments_are_bounded_and_repeated():
    codec, sources, _ = small()
    assert codec.steps
    rebuilt = Codec(**codec.dump())
    for stage in codec.steps:
        for left, right in stage:
            piece = left + right
            assert "\n" not in piece and len(lex(piece)) <= MAX_PIECE
            assert sum(piece in x for x in sources) >= MIN_PROGRAMS
    for code in sources:
        ids = rebuilt.program(code)
        assert 3 not in ids and rebuilt.text(ids) == code
    assert not any(x in codec.words for x in sources)


def test_arguments_respect_unicode_strings_and_attributes():
    raw = "def solve(词, m):\n    结果 = 词.m(m, '词', 'm')\n    return 结果"
    canonical = encode_arguments(raw)
    assert "_arg0.m(_arg1, '词', 'm')" in canonical
    assert restore_names(canonical, ["词", "m"]) == raw
    for bad in (["结果", "m"], ["a", "a"], ["for", "x"], ["x"], ["x,y", "y"]):
        assert restore_names(canonical, bad) == canonical
    assert encode_arguments("def solve(x):\n    _arg0=x\n    return _arg0") is None
    assert encode_arguments("no valid function") is None


def test_two_independent_generated_fragments_form_a_new_body():
    p = "def solve(a):\n    out = []\n    for n in a:\n        out.append(n + 1)\n    return max(out)"
    q = "def solve(b):\n    terms = []\n    for v in b:\n        terms.append(v * 2)\n    return sum(terms)"
    inserted = list(weave([p, q]))
    assert any("out.append(n + 1)" in text and "return sum(out)" in text for text in inserted)
    assert len(inserted) == len(set(inserted))
    assert all(clean(x) == x and code_shape(x).valid and not read_before_write(x) for x in inserted)
    assert not list(weave([p, p]))
    assert not list(weave([p, q.replace("solve(b)", "solve(b, n)")]))
    assert not list(weave([p, "def solve(a):\n    x = 2\n    return x + 1"]))


def test_reject_incomplete_candidates_and_deduplicate_aliases():
    pool = Population()
    pool.add("def solve(arg):\n    return arg", True, "one")
    pool.add("def solve(n):\n    return n", True, "two")
    pool.add("def solve(n):\n    return y", True, "missing")
    pool.add("def solve(n):\n    return n-1", False, "truncated")
    assert len(pool.members) == 1 and pool.rejected == 2 and pool.duplicates == 1


def test_lexical_and_role_losses_reach_every_parameter_group():
    torch.manual_seed(19)
    codec, sources, questions = small()
    net = Induction(len(codec.inputs) + 2, len(codec.words), d=48)
    code = pad([codec.program(t) for t in sources])
    q = pack([codec.question(t) for t in questions])
    a, b = zip(*(signature(t) for t in sources), strict=True)
    loss, _, _ = net.loss(q, code, torch.tensor(a) - 1, torch.tensor(b, dtype=torch.float))
    loss.backward()
    assert loss.isfinite() and all(
        p.grad is not None and p.grad.isfinite().all() for p in net.parameters()
    )
    net.eval()
    packed = pack([codec.question(questions[0]), codec.question(questions[0] * 8)])
    alone = pack([codec.question(questions[0])])
    with torch.no_grad():
        assert torch.allclose(net.read(*alone)[0][0], net.read(*packed)[0][0], atol=2e-5, rtol=1e-5)


def test_attention_signatures_without_any_variable_mentions():
    roles = signature("def solve(x):\n    return x")[1]
    rows = [example(q, ["x"], roles) for q in ("反过来读", "把它重复一次")]
    net = InputRoles().eval()
    loss = net.loss(*batch(rows))
    assert torch.isfinite(loss)
    assert view("给定 abc，返回 abc 最后一项。")[1] == view("给定 xyz，返回 xyz 最后一项。")[1]
    first, second, allnames = net.infer(["没有变量", "给定 alpha 和 beta，返回二者之和"])
    assert first.size(0) == second.size(0) == 2 and not allnames[0] and len(allnames[1]) == 2


def test_render_only_confident_distinct_names():
    assert names_for(
        {"n": torch.tensor([-12.0, 13.0, -9.0]), "a": torch.tensor([-11.0, -9.0, 12.0])}, 2
    ) == ["n", "a"]
    assert names_for({"n": torch.ones(3)}, 1) == []


def test_learned_ranker_can_prefer_informative_dimension():
    torch.manual_seed(34)
    rows = torch.randn(18, 5, len(FEATURES))
    rows[:, 0, 2] += 6.0
    w = fit(rows)
    assert torch.isfinite(w).all() and (w >= 0).all()
    assert int((rows @ w).argmax(-1).eq(0).sum()) == 18


def test_fingerprint_erases_literals_but_keeps_operations():
    from natlife.induction_audit import family

    a = "def solve(values):\n    return sum(values) + 2"
    b = "def solve(x):\n    return sum(x) + 19"
    c = "def solve(x):\n    return sum(x) * 19"
    assert family(a) == family(b) != family(c)


def test_interfaces_require_no_training_program_lookup():
    from natlife.induction_rank import meter

    codec, sources, questions = small()
    net = Induction(len(codec.inputs) + 2, len(codec.words), d=48).eval()
    with torch.no_grad():
        state = net.read(*pack([codec.question(questions[0])]))
        scores, prior = meter(net, codec, state, sources)
        assert scores.shape == (len(sources), 3) and prior.shape == (len(sources),)
        assert scores.isfinite().all() and prior.isfinite().all()


def test_joins_limit_is_enforced_before_generation():
    p = "def solve(v):\n    x = [2]\n    return max(x)"
    q = "def solve(v):\n    y = [8]\n    return sum(y)"
    assert len(list(weave([p, q], 0))) == 0
    assert len(list(weave([p, q], 1))) == 1


def test_comparison_rejects_mismatched_prompts():
    left = dict(question_sha256="a", total=1, passed=0, status="wrong", submission="x")
    right = dict(left, passed=1, status="small_cases_passed", submission="y")
    assert compare([left], [right]) == dict(won=1, lost=0, different=1, delta_samples=1)
    with pytest.raises(ValueError):
        compare([left], [dict(right, question_sha256="b")])

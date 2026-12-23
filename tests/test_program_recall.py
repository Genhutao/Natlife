"""Small artificial programs only. No candidate is executed on the host."""

import tokenize as tk
from random import Random

import pytest
import torch

from natlife.induction_audit import family
from natlife.program_provenance import fingerprint, structural
from natlife.program_recall import (
    BOUND,
    CLUSTER,
    END,
    HIDDEN,
    Policy,
    Writer,
    dependencies,
    generate,
    units,
    unpack,
)
from natlife.program_recall_fit import build, data
from natlife.program_recall_run import CourseScreen, assess

FIRST = "def solve(x):\n    return x + 1"
ALT = "def solve(z):\n    return z + 2"
OTHER = "def solve(y):\n    return y * 3"


def test_pieces_and_identifier_distance():
    src = "def solve(items):\n    n=0\n    for item in items:\n        n+=item\n    return n"
    parts = units(src)
    assert structural(unpack(parts)) == structural(src)
    assert all(1 <= len(p) <= BOUND for p in parts)
    assert all(all(t != tk.NEWLINE for t, _ in p[:-1]) for p in parts)
    a = ((tk.NAME, "a"),)
    empty = ((tk.OP, "+"),)
    assert dependencies([a, a]) == [1, 2]
    assert dependencies([a] + [empty] * 8 + [a])[-1] == 4
    assert dependencies([a, a + ((tk.NAME, "unseen"),)]) == [1, 3]


def test_training_supervision_reaches_all_heads():
    with torch.random.fork_rng():
        torch.manual_seed(23872)
        vocab, pieces, rows = data([("给出结果" + str(n), p) for n, p in enumerate([FIRST, ALT, OTHER])])
        net = Policy(len(vocab) + 1, len(pieces))
        (batch,) = build(rows, Random(3), 48)
        loss, _, count = net.loss(*batch)
        assert count == sum(len(units(p)) + 1 for p in [FIRST, ALT, OTHER])
        loss.backward()
        assert torch.isfinite(loss)
        assert all(t.grad is not None and t.grad.isfinite().all() for t in net.parameters())
        assert net.aux.weight.grad[:-8].abs().max() > 0
        assert net.aux.weight.grad[-8:].abs().max() > 0
        assert net.recur.weight_hh_l0.grad.abs().max() > 0
        assert net.focus.weight.grad.abs().max() > 0


def test_incomplete_last_output_cluster():
    with torch.random.fork_rng():
        torch.manual_seed(94532)
        n = CLUSTER * 2 + 3
        net = Policy(2, n)
        z = torch.randn(20, HIDDEN)
        score, choice = net.next_token(z, n)
        oracle = net.cluster(z).log_softmax(-1)[:, :, None] + torch.einsum(
            "bh,ghc->bgc", z, net.local
        ).log_softmax(-1)
        truth = oracle.flatten(1)[:, END:n].max(-1)
        torch.testing.assert_close(score, truth.values)
        assert torch.equal(choice, truth.indices + END)


def test_generation_no_lookup_or_backup(monkeypatch):
    # Skip arbitrary generation by making the END token the first action.
    package = {"weights": Policy(1, 3).state_dict(), "units": [(), (), ()], "terms": {}}

    def end(net, z, n):
        return torch.zeros(len(z)), torch.full((len(z),), END, dtype=torch.long)

    monkeypatch.setattr(Policy, "next_token", end)
    assert Writer(package).generate([]) == []
    qs = ["输入测试一", "完全无关的句子"]
    out = generate(package, object(), qs)
    assert out == [
        {
            "question_sha256": fingerprint(q),
            "answer": "",
            "diag": {"mode": "program_recall", "chunks": 0, "ended": True},
        }
        for q in qs
    ]


def test_history_training_and_validation_prompt_screening():
    screen = CourseScreen([("旧题", FIRST, "p")], [("输入 nums[i] ≤ 3", ALT)], [("间距 7", OTHER)])
    assert screen.check("新题", "另一个题面", "def solve(y):return y+2")["structure"]
    assert screen.check("输入 vals[j] <= 3", "题面", OTHER)["canonical_overlap"]
    assert screen.check("间距7", "题面", OTHER)["surface_overlap"]
    assert screen.check("旧题", "题面", OTHER)["same_question"]
    assert not screen.check("内容不同", "题面", OTHER)["overlap"]


@pytest.mark.parametrize(
    "invalid", ["seen", "held", "unfinished", "unclean", "reused", "failed", "unparseable", "clear"]
)
def test_candidate_exclusions(invalid):
    row = {
        "answer": ALT if invalid != "unparseable" else "def solve(,",
        "status": "small_cases_passed" if invalid != "failed" else "runtime",
        "static": invalid != "unclean",
        "diag": {"ended": invalid != "unfinished"},
        "origin": {"overlap": invalid == "reused", "canonical_overlap": False, "surface_overlap": False},
    }
    train = {family(FIRST)} if invalid == "seen" else set()
    held = {family(FIRST)} if invalid == "held" else set()
    assert structural(FIRST) != structural(ALT) and family(FIRST) == family(ALT)
    assert assess(row, train, held)["novel_family_candidate"] == int(invalid == "clear")


def test_paired_diagnostics_refuse_unpaired_prompt_and_wrong_shape():
    from natlife.program_recall_compare import compare, outcome, phrases

    a = {"answer": FIRST, "passed": 2, "total": 2, "question_sha256": "hash", "static": True}
    b = dict(a, answer=OTHER, passed=1)
    stats = compare([a], [b])
    assert stats["lost"] == 1 and stats["gained"] == 0
    assert stats["current_parsed"] == stats["previous_parsed"] == 1
    with pytest.raises(ValueError):
        compare([a], [dict(a, question_sha256="other")])
    with pytest.raises(ValueError):
        compare([a], [dict(a, total=4)])
    with pytest.raises(ValueError):
        phrases(
            {"original_wording": [("a", 1)], "rewritten": [("b", 2)]},
            {"original_wording": [a], "rewritten": [b]},
            set(),
            "rewritten",
        )
    assert outcome("") == "empty"
    assert outcome("x = y)") == "delimiter"
    assert outcome("if x:\ny=1") == "indentation"
    assert outcome("x = =") == "other_syntax"

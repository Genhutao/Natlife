"""Numerical stream transport and sealed graph execution contracts."""

import ast
from collections import Counter

import pytest
import torch

from natlife import program_fold_run as run
from natlife.continual import digest
from natlife.program_fold import Composer, candidates
from natlife.program_fold_course import NULL, language, streams
from natlife.program_fold_eval import bank, outcomes, reductions
from natlife.program_fold_fit import FIT, MODEL, base, extraction, sources
from natlife.program_semantic_fit import ROOT, stamped
from natlife.program_shift_course import records


def test_only_local_stream_supervision():
    samples = list(streams())
    data = list(language())
    info = run.protocol.load(FIT)
    assert info["sources"] == sources()
    assert stamped(samples) == info["streams"] and stamped(data) == info["text"]
    assert all(sum(a != b for a, b in zip(y, NULL, strict=True)) <= 1 for _, y in data)
    assert all("def solve" not in source and "edges" not in source for _, _, source in samples)
    assert len(samples) == 24
    changes = list(extraction(samples))
    assert Counter(k for x, i, k, t in changes) == {j: 6 for j in range(4)}
    assert all(len(x) >= 3 and i != 0 for x, i, _, _ in changes)
    # The frozen course has a positional coincidence. Verify this explicitly
    # here, then require the same numerical edits after shifting that position.
    assert set(i for x, i, k, t in changes) == {2}
    assert all(len({tuple(t) for _, _, m, t in changes if m == k}) == 1 for k in range(4))
    steps = [(i, k, s.replace("table = {}", "table = []") if k else s) for i, k, s in samples]
    with pytest.raises(ValueError, match="single operation"):
        list(extraction(steps))


def test_inference_never_imports_eval_or_known_programs():
    for file in ("program_fold.py", "program_fold_course.py", "program_fold_fit.py"):
        tree = ast.parse((ROOT / file).read_text(encoding="utf8"))
        imports = [n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) and n.module]
        assert all(
            not s.endswith(
                (
                    "_eval",
                    "_run",
                    "_worker",
                    "_blind",
                    "wasm_judge",
                    "code_oracles",
                    "code_challenge",
                )
            )
            for s in imports
        )
        if file == "program_fold.py":
            assert not any(s.endswith(("_course", "_fit")) for s in imports)
        assert all(
            not (
                isinstance(n, ast.Call)
                and isinstance(n.func, ast.Name)
                and n.func.id in ("exec", "eval", "compile")
            )
            for n in ast.walk(tree)
        )


def test_aggregates_on_all_signs_and_reductions():
    assert reductions([]) == (0, 0, 0, 0)
    assert reductions([-5, 0, 4]) == (-1, 9, 41, 5)
    assert outcomes((0, 2, 1, 2), [(-5,)], 1) == (-3, 3, 9, 3)
    assert outcomes((0, 2, 1, 2), [(-5,)], 2) == (-1,) * 4
    assert outcomes((0, 1, 0, 1), [(-8, 1), (5, 5)], 0) == (-7, 9, 50, 5)
    assert outcomes((1, 1, 0, 1), [(-8, 1), (5, 5)], 0) == (10, 10, 65, 8)
    assert outcomes((0, 2, 0, 3), [(9, 1), (0, 4)], 0) == (4, 4, 16, 4)
    assert outcomes((0, 1, 0, 4), [(8,), (0, 3)], 1) == (0, 0, 0, 0)


def test_transfer_inputs_distinguish_modes():
    labels, texts = run.collection()
    assert len(set(labels)) == len(set(texts)) == 64
    graph_programs = dict(records())
    assert all(y[:-1] not in graph_programs and y[2] and y[4] for y in labels)
    table = bank()
    assert set(table) == set(labels)
    assert {len(v) for v in table.values()} == {114}
    assert len({tuple(y for _, y in rows) for rows in table.values()}) == 64
    assert max(abs(y) for rows in table.values() for _, y in rows) < 2**53
    for g in (1, 2):
        assert len({stamped([x for x, y in v]) for k, v in table.items() if k[0] == g}) == 1


def test_variable_alpha_renaming_and_composition():
    if not all(p.exists() for p in (MODEL, run.PRIOR)):
        pytest.skip("local weights not available")
    model = Composer(torch.load(MODEL, map_location="cpu", weights_only=True), base())
    for _, source in records():
        original = ast.parse(source)
        expected = list(candidates(original))
        renamed = ast.parse(source)
        for node in ast.walk(renamed):
            if isinstance(node, ast.Name):
                node.id = "v_" + node.id
        assert [x for _, x in candidates(renamed)] == [x for _, x in expected]
        for label in (0, 1, 2, 3):
            output, index = model.compose(source, label)
            alt, position = model.compose(ast.unparse(renamed), label)
            assert index == position and index > 0
            assert ast.parse(alt).body and ast.parse(output).body
            if label == 0:
                assert ast.dump(original) == ast.dump(ast.parse(output))
            else:
                assert ast.dump(original) != ast.dump(ast.parse(output))


def test_site_beats_position_on_fresh_permutations():
    if not all(p.exists() for p in (MODEL, run.PRIOR)):
        pytest.skip("local weights not available")
    model = Composer(torch.load(MODEL, map_location="cpu", weights_only=True), base())
    probes = []
    # Offset the original stream update using independent, unused metadata.
    for i, k, s in streams():
        for n in (1, 2, 4):
            variant = "".join(f"        marker_{j} = suffix + head\n" for j in range(n))
            source = s.replace("        channel =", variant + "        channel =")
            probes.append(((i, n), k, source))
    shifts = list(extraction(probes))
    assert {pos for _, pos, _, _ in shifts} == {3, 4, 6}
    plain = {i: s for i, k, s in probes if k == 0}
    for i, k, s in probes:
        out, site = model.compose(plain[i], k)
        assert site == 2 + i[1]
        assert ast.dump(ast.parse(out)) == ast.dump(ast.parse(s))

    # Swap adjacent independent assignments without mapping any variable names.
    def swapped(program):
        tree = ast.parse(program)
        changed = 0
        for block in ast.walk(tree):
            body = getattr(block, "body", None)
            if not isinstance(body, list):
                continue
            for j, (a, b) in enumerate(zip(body, body[1:])):
                if not all(
                    isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name)
                    for node in (a, b)
                ):
                    continue
                if any(
                    isinstance(x, ast.Name) and x.id == a.targets[0].id for x in ast.walk(b.value)
                ):
                    continue
                if any(
                    isinstance(x, ast.Name) and x.id == b.targets[0].id for x in ast.walk(a.value)
                ):
                    continue
                if not (isinstance(a.value, ast.BinOp) and isinstance(a.value.op, ast.Add)):
                    continue
                if not isinstance(b.value, (ast.IfExp, ast.BinOp)):
                    continue
                body[j], body[j + 1] = b, a
                changed += 1
        assert changed == 1
        return ast.unparse(tree)

    for _, source in records():
        counter = swapped(source)
        for mode in (1, 2, 3):
            out, site = model.compose(source, mode)
            altered, other = model.compose(counter, mode)
            assert (site, other) == (2, 1)
            assert ast.dump(ast.parse(swapped(out))) == ast.dump(ast.parse(altered))


def test_seal_checks_and_controls():
    if not all(p.exists() for p in (MODEL, run.PRIOR, run.SEAL, run.RECEIPT)):
        pytest.skip("requires local seal")
    proof = run.protocol.load(run.RECEIPT)
    seal = run.protocol.load(run.SEAL)
    assert digest(run.SEAL) == proof["seal"]
    assert stamped(seal["manifest"]) == proof["manifest"]
    assert seal["manifest"]["training"] == digest(FIT)
    assert seal["manifest"]["execution"] == digest(ROOT / "program_fold_run.py")
    outputs = run.submissions(run.collection()[1])
    assert outputs == seal["outputs"]
    for active, pooled, additive in zip(*(outputs[k] for k in run.BRANCHES), strict=True):
        assert active["question"] == pooled["question"] == additive["question"]
        assert active["fields"] == additive["fields"]
        assert active["fields"][-1] == pooled["fields"][-1]
        assert additive["site"] == -1

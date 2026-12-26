from dataclasses import replace
from random import Random

import pytest
import torch
from torch.nn import functional as F

from natlife import program_repair as repair
from natlife.program_actions_run import hashed
from natlife.program_binder import trace, vector, vocabulary
from natlife.program_contract_state import KINDS
from natlife.program_reason import VARIANTS, Reasoner
from natlife.program_reason_course import plans, teaching_program, wording
from natlife.program_repair import Repairer, RepairWriter, optimize
from natlife.program_repair_data import _labels, batches, compile_course, first_error
from natlife.program_usage_signatures import build


def problems():
    chosen = [
        next(p for p in plans(False) if p[0] == i and p[-1] == r)
        for i, r in [(0, 0), (1, 3), (6, 2), (7, 3), (8, 1), (10, 0), (13, 2), (3, 3)]
    ]
    train = [
        (wording(k, j), teaching_program(k), "reason_course")
        for k in chosen
        for j in (0, 1)
    ]
    originals = train[1::2]
    shadow = {
        hashed(trace(s)[0]): (
            q,
            None if i == 1 else s if i == 0 else originals[i - 1][1],
        )
        for i, (q, s, _) in enumerate(originals)
    }
    return train, shadow


@pytest.fixture(scope="module")
def course():
    torch.set_num_threads(1)
    train, shadow = problems()
    return compile_course(train, {"training": hashed(train)}, shadow)


def test_vocabulary_and_shadow_alignment(course):
    train, shadow = problems()
    sparse = vocabulary(q for q, _, _ in train)
    assert max(sparse.values()) >= len(sparse) + 2
    vocab = course["spec"]["vocab"]
    assert list(vocab) == list(sparse)
    assert list(vocab.values()) == list(range(2, len(vocab) + 2))
    # A dense parent vocabulary keeps every id unchanged.
    dense = vocabulary(q for q, _, _ in train * 2)
    assert compile_course(train * 2, {}, shadow)["spec"]["vocab"] == dense

    labels = course["repair"]
    assert course["stats"]["repair"]["counts"] == {
        "identical": 1,
        "unavailable": 1,
        "divergent": 6,
    }
    for forms, states, target, _, i in course["rows"]:
        expected = [vector(q, vocab) for q, _, _ in train[2 * i : 2 * i + 2]]
        torch.testing.assert_close(forms, expected)
        prompt, observed, wrong, position = labels["drafts"][i]
        assert torch.equal(prompt, expected[1])
        assert states[0, 0] == 1 and torch.equal(states[1:, 0], target[:-1])
        assert len(labels["kinds"][i]) == len(target)
        assert wrong == (i != 0)
        if i == 1:
            assert observed.tolist() == [[1, 0, 0, 0]]
        else:
            assert torch.equal(observed, course["drafts"][max(0, i - 1)])
        if i < 2:
            assert position == -1
        else:
            assert position >= 0 and target[position] != observed[position, 0]
            assert torch.equal(target[:position], observed[:position, 0])
    assert labels["contracts"][:, 0].eq(2).all()
    assert labels["contracts"][:, 2].eq(KINDS.index("number")).all()
    assert labels["contracts"][:, 3:-1].eq(-1).all()
    assert labels["contracts"][2, 1] == KINDS.index("nested")
    assert labels["contracts"][4, 1] == KINDS.index("text")


def test_uncertain_types_are_not_supervised():
    train, _ = problems()
    code, events, _ = trace(train[0][1])
    entry = build(train[:2])[0][code]
    syntax = replace(entry, method="syntax")
    contract, structure, kinds = _labels(code, syntax, events)
    assert contract[0] == 2 and set(contract[1:]) == {-1}
    assert set(kinds) == {-1}
    assert structure[repair.CUES.index("arg0.row2")] == -1
    assert structure[repair.CUES.index("flow.For")] == 1
    uncertain = replace(entry, ambiguous=("arg0", "result"))
    contract, _, _ = _labels(code, uncertain, events)
    assert contract[1] == contract[-1] == -1
    assert contract[2] == KINDS.index("number")


def test_reject_misaligned_training_evidence():
    train, shadow = problems()
    with pytest.raises(ValueError, match="training SHA"):
        compile_course(train, {"training": hashed(train[:-1])}, shadow)
    key, other, *_ = shadow
    shadow[key] = shadow[other]
    with pytest.raises(ValueError, match="shadow question"):
        compile_course(train, {}, shadow)
    del shadow[key]
    with pytest.raises(ValueError, match="shadow keys"):
        compile_course(train, {}, shadow)


def test_first_error_mask():
    target = torch.tensor([3, 4, 5])
    for draft in ([], [1], [3, 4], [3, 4, 0], [3, 4, 5], [3, 4, 5, 6]):
        assert first_error(target, torch.tensor(draft, dtype=torch.long)) == -1
    assert first_error(torch.tensor([3, 0]), target) == -1
    assert first_error(target, torch.tensor([8, 4])) == 0
    assert first_error(target, torch.tensor([3, 9, 6])) == 1


@pytest.mark.parametrize("widths", [[], [2, 3]])
@torch.inference_mode()
def test_incremental_matches_causal_teacher_forcing(course, widths):
    torch.manual_seed(98)
    net = Repairer(course["spec"], widths, course["stats"]["semantic_count"]).eval()
    x, states, *_, observed, _, _ = next(
        batches(course, Random(55), 8, 1, 1, shadow_rate=1)
    )
    # Include a missing draft, a scope change and positions beyond the draft.
    states = states[:, :20]
    for mode in VARIANTS:
        enc = net.encode(x, mode=mode, draft=observed[:, :12])
        expected = net(enc, states)[0]
        cache, outputs = None, []
        for step in states.split(1, dim=1):
            scores, cache = net(enc, step, cache)
            outputs.append(scores)
        torch.testing.assert_close(
            torch.cat(outputs, dim=1), expected, atol=3e-6, rtol=1e-5
        )
        changed = states.clone()
        changed[:, 10:] = 0
        torch.testing.assert_close(net(enc, changed)[0][:, :10], expected[:, :10])


@torch.inference_mode()
def test_supervision_enters_only_after_prediction(course, monkeypatch):
    torch.manual_seed(14)
    net = Repairer(course["spec"], [], course["stats"]["semantic_count"]).eval()
    batch = next(batches(course, Random(55), 8, 1, 1, shadow_rate=1))
    x, states, y, _, _, _, clean, observed, errors, auxiliary = batch
    contract, structure, kinds, positions = auxiliary
    assert kinds[y == 0].eq(-1).all()
    captured = []
    original = repair.weighted_loss

    def record(scores, *args):
        captured.append(scores)
        return original(scores, *args)

    monkeypatch.setattr(repair, "weighted_loss", record)
    full_loss, _ = net.objective(*batch)
    first, revised = captured
    torch.testing.assert_close(first, net(net.encode(x), states)[0])
    enc = net.encode(x, mode="revision", draft=observed)
    torch.testing.assert_close(revised, net(enc, states)[0])
    without = (contract, structure, kinds, torch.full_like(positions, -1))
    masked_loss, _, extra = net.objective(*batch[:-1], without, detailed=True)
    assert extra[:4].eq(0).all()
    valid = positions >= 0
    selected = (valid.nonzero().flatten(), positions[valid])
    correction = F.cross_entropy(revised[selected], y[selected])
    location = F.cross_entropy(enc[2].location[valid], positions[valid])
    torch.testing.assert_close(
        full_loss - masked_loss, 0.16 * correction + 0.045 * location
    )

    # Change the clean reference and every auxiliary target independently of
    # the actual draft, question and causal state used at inference.
    other = net.objective(
        x, states, y.flip(0), *batch[3:6], clean.flip(0), observed, 1 - errors, None
    )[0]
    assert torch.isfinite(other) and other != full_loss
    torch.testing.assert_close(captured[-2], first)
    torch.testing.assert_close(captured[-1], revised)


def test_clean_controls_have_no_localization_target(course):
    batch = next(batches(course, Random(27), 8, 1, 1, shadow_rate=0))
    clean, observed, errors, auxiliary = batch[-4:]
    assert torch.equal(clean, observed)
    assert errors.eq(0).all() and auxiliary[-1].eq(-1).all()
    net = Repairer(course["spec"], [], course["stats"]["semantic_count"])
    loss, _, extra = net.objective(*batch, detailed=True)
    assert torch.isfinite(loss) and extra[:4].eq(0).all()
    loss.backward()
    assert all(p.grad.isfinite().all() for p in net.parameters() if p.requires_grad)


def test_writer_uses_only_weights_grammar_and_question(course):
    torch.manual_seed(41)
    spec = course["spec"]
    dim = course["stats"]["semantic_count"]
    package = dict(**spec, weights=Repairer(spec, [], dim).state_dict())
    writer = RepairWriter(package, [], dim)
    question = problems()[0][0][0]
    for mode in VARIANTS:
        (row,) = writer.generate([question], mode=mode)
        assert row["diag"]["mode"] == "program_reason_" + mode
        assert ("draft_ended" in row["diag"]) == (mode == "revision")


def test_training_smoke(course):
    torch.manual_seed(41)
    data = course
    spec = data["spec"]
    dim = data["stats"]["semantic_count"]
    for widths in ([], [2, 3]):
        parent = Reasoner(spec, widths, dim)
        net = Repairer(spec, widths, dim)
        assert net.initialize_parent(dict(**spec, weights=parent.state_dict())) == len(
            spec["vocab"]
        )
        with pytest.raises(ValueError, match="grammar or vocabulary"):
            net.initialize_parent({**spec, "vocab": {}, "weights": parent.state_dict()})
        batch = next(batches(data, Random(55), 8, 1, 1, shadow_rate=1))
        loss, stats, extra = net.objective(*batch, detailed=True)
        assert torch.isfinite(loss) and len(stats) == 8 and int(extra[0]) == 6
        loss.backward()
        assert not [
            k
            for k, p in net.named_parameters()
            if ((p.grad is None) == p.requires_grad)
            or (p.grad is not None and not p.grad.isfinite().all())
        ]
        for layer in (
            net.repair.next_kind,
            net.repair.ledger.kind,
            net.repair.locate,
            net.repair.edit,
            net.repair.profile[-1],
        ):
            assert layer.weight.grad.abs().sum() > 0
        assert next(optimize(net, data, Random(9), 1, 4, False))["positions"] == int(
            stats[0]
        )

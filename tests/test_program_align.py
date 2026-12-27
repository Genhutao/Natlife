"""Synthetic unit fixtures only. No evaluation problems or submitted code execution."""

from random import Random

import pytest
import torch

from natlife.program_actions_run import hashed
from natlife.program_align import (
    AlignedWriter,
    Alignment,
    Revision,
    draft_tensor,
    scatter_copy,
    subtree_means,
    tree_tensor,
)
from natlife.program_align_data import (
    batches,
    collect,
    frozen_features,
    labels,
    objective,
    prefix_states,
)
from natlife.program_align_fit import path
from natlife.program_binder import pad, trace, vector
from natlife.program_repair import Repairer, RepairWriter

LEFT = "def solve(a):\n    x = a + 1\n    return x"
LONGER = "def solve(a):\n    x = a + 1\n    x += 1\n    return x"
RENAMED = "def solve(y):\n    z = y + 1\n    return z"


@pytest.fixture(scope="module")
def model():
    torch.manual_seed(412)
    torch.set_num_threads(1)
    tags, actions, slots = {}, {}, {}
    for s in (LEFT, LONGER, RENAMED):
        for slot, tag, act in trace(s)[1]:
            tags.setdefault((slot, tag), len(tags) + 1)
            index = actions.setdefault(act, len(actions) + 2)
            slots.setdefault(slot, set()).add(index)
    spec = {
        "tags": tags,
        "symbols": [(), (), *actions],
        "edges": 2,
        "options": {k: sorted(v) for k, v in slots.items()},
        "vocab": {"甲": 2, "乙": 3, "丙": 4},
    }
    net = Repairer(spec, [], 3).eval()
    parent = RepairWriter(dict(**spec, weights=net.state_dict()), [], 3)
    parent.net.requires_grad_(False)
    head = Alignment(tags, len(spec["symbols"])).eval()
    return parent, head


def encoded(parent, code):
    _, tree, states = tree_tensor(code, parent.tags, parent.actions)
    return tree, prefix_states(states, tree[:, 0], parent.tags, parent.actions)


def test_exact_nested_spans_and_renaming(model):
    parent, _ = model
    tree, states = encoded(parent, LEFT)
    other, _ = encoded(parent, RENAMED)
    assert torch.equal(tree, other)
    assert tree[0, 4] == len(tree)
    assert torch.all(tree[:, 4] > torch.arange(len(tree)))
    assert torch.all(tree[:, 4] <= len(tree))
    assert states[0, 0] == 1
    assert torch.equal(states[1:, 0], tree[:-1, 0])
    events = trace(LEFT)[1]
    binary = next(j for j, (_, _, action) in enumerate(events) if action[0] == "bin")
    assert events[tree[binary, 4] - 1][0] == "math"
    assert tree[1, 4] > tree[binary, 4]  # the assignment also includes its target
    assert tree[tree[1, 4], 0] == parent.actions[("return", True)]


def test_insert_delete_and_equivalent_labels(model):
    parent, _ = model
    a, _ = encoded(parent, LEFT)
    b, _ = encoded(parent, LONGER)
    assert labels(a, a).tolist() == list(range(1, len(a) + 1))
    ab, ba = labels(a, b), labels(b, a)
    assert ab[-1] == len(b) and ba[-1] == len(a)
    assert (ba == 0).sum() == len(b) - len(a)
    assert (ab > torch.arange(1, len(a) + 1)).any()
    assert (ba[-2:] < torch.arange(len(b) - 1, len(b) + 1)).all()


def test_padding_copy_and_no_candidate(model):
    parent, head = model
    short, st = encoded(parent, LEFT)
    long, _ = encoded(parent, LONGER)
    ids = torch.tensor([[2, 2, 3]])
    copy = scatter_copy(torch.tensor([[[0.1, 0.2, 0.3, 0.4]]]), ids, 4)
    torch.testing.assert_close(copy, torch.tensor([[[0.0, 0.0, 0.5, 0.4]]]))
    x = torch.tensor([[[3.0], [1.0], [800.0]]])
    mean = subtree_means(
        x, torch.tensor([[2, 2, 0]]), torch.tensor([[True, True, False]])
    )
    assert mean.flatten().tolist() == [2.0, 1.0, 0.0]
    q = vector("甲", parent.vocab)[None]
    c, flow = frozen_features(parent.net, q, st[None])
    one = head.prepare(short[None], parent.net.context(short[None, :, :4]))
    padded = pad([short, long])[:1]
    both = head.prepare(padded, parent.net.context(padded[:, :, :4]))
    s1 = head.scores(one, st[None], c, flow)
    s2 = head.scores(both, st[None], c, flow)
    assert torch.isneginf(s2[:, :, 1 + len(short) :]).all()
    torch.testing.assert_close(head.bonus(s1, one), head.bonus(s2, both))
    absent = draft_tensor("pass", parent.tags, parent.actions)[None]
    bad = head.prepare(absent, parent.net.context(absent[:, :, :4]))
    scores = head.scores(bad, st[None], c, flow)
    assert torch.isfinite(scores[:, :, 0]).all()
    assert not head.bonus(scores, bad).any()
    assert torch.isneginf(s1[0, 0, 2:]).all()  # no statement in a root slot


def test_incremental_replay_and_causality(model):
    parent, head = model
    target, st = encoded(parent, LONGER)
    draft = encoded(parent, LEFT)[0][None]
    states = st[None]
    x = vector("甲乙", parent.vocab)[None]
    memory = head.prepare(draft, parent.net.context(draft[:, :, :4]))
    c, flow = frozen_features(parent.net, x, states)
    expected = head.bonus(head.scores(memory, states, c, flow), memory)
    changed = states.clone()
    changed[:, 5:, 0] = 1
    c2, f2 = frozen_features(parent.net, x, changed)
    scores = head.scores(memory, changed, c2, f2)
    torch.testing.assert_close(expected[:, :5], head.bonus(scores, memory)[:, :5])
    runner = Revision(parent.net, head, draft, 2.0)
    enc = runner.encode(x)
    base = parent.net(enc[0], states)[0]
    hidden = None
    outputs = []
    for t in range(len(target)):
        logits, hidden = runner(enc, states[:, t : t + 1], hidden)
        outputs.append(logits)
    torch.testing.assert_close(
        torch.cat(outputs, 1), base + 2.0 * expected, rtol=2e-5, atol=2e-5
    )
    with pytest.raises(ValueError):
        runner(enc, states)


def test_isolation_aliases_alternate_forms_and_gradient(model):
    parent, head = model
    train = [("甲", LEFT, "u"), ("乙", RENAMED, "u"), ("丙", LONGER, "v")]
    a, b = (hashed(trace(x)[0]) for x in (LEFT, LONGER))
    shadow = {a: ("甲", LONGER), b: ("丙", LEFT)}
    rows, stats = collect(train, shadow, parent, 10, 50)
    assert stats["selected"] == 2 and stats["multiple_forms"] == 1
    with pytest.raises(ValueError, match="verified variant"):
        collect(train, {**shadow, a: ("丙", LEFT)}, parent, 10, 50)
    with pytest.raises(ValueError, match="accepted course"):
        collect(train, {a: shadow[a]}, parent, 10, 50)
    batch = next(batches(rows, parent.vocab, Random(8), 2))
    assert batch[0].ne(batch[1]).any()
    assert torch.equal(batch[-1].eq(-1), batch[2][:, :, 0].eq(0))
    loss, stats = objective(parent.net, head, batch)
    assert torch.isfinite(loss) and stats[0] > 0
    loss.backward()
    assert all(
        p.grad is not None and torch.isfinite(p.grad).all() for p in head.parameters()
    )
    assert all(p.grad is None for p in parent.net.parameters())


def test_empty_input_and_namespaces(model):
    parent, head = model
    reader = AlignedWriter(parent, head, 2.0)
    assert reader.generate([]) == []
    with pytest.raises(ValueError):
        reader.generate([], mode="unknown")
    with pytest.raises(ValueError):
        path("../unsafe", ".pt")
    assert path("pilot1", ".pt").name == "program_align_pilot1.pt"


def test_missing_draft_exactly_preserves_parent_and_legal_step(model):
    parent, head = model
    _, states = encoded(parent, LONGER)
    x = vector("甲乙", parent.vocab)[None]
    missing = draft_tensor("", parent.tags, parent.actions)[None]
    revision = Revision(parent.net, head, missing, 2.0)
    encoded_pair = revision.encode(x)
    state = states[None, 0:1]
    expected, _ = parent.net(encoded_pair[0], state)
    actual, _ = revision(encoded_pair, state)
    assert torch.equal(actual, expected)


def test_pointer_never_grants_lexical_visibility(model):
    from natlife.program_binder import Frames

    parent, _ = model
    tree = Frames()
    tree.enter(None, 1)
    # A load copied from later in a draft may have high attention at an earlier
    # site, but the same grammar that reads the live prefix still rejects it.
    late = next(
        symbol
        for symbol in parent.symbols
        if symbol and symbol[0] == "load" and symbol[1].startswith("v")
    )
    assert not tree.legal_expr(late, "result", None)
    tree.live[late[1]] = "num"
    assert tree.legal_expr(late, "result", None)

"""The search must depend only on learned parameters and a question, never a test vector."""

import io
from random import Random

import torch

from natlife.compositional_code import load_contextual
from natlife.duplex_review import Duplex, ReverseReader, propose, rank
from natlife.duplex_train import Partition, paired
from natlife.program_model import BOS, CONFIG, EOS, vocabulary
from natlife.variety_program import LinkedProgram


def test_duplex_ranking_is_question_local():
    scores = torch.tensor([[-1.0, -1.0], [-1.0, -1.0]])
    finished = torch.ones_like(scores, dtype=torch.bool)
    agreement = torch.tensor([[1.0, 3.0], [4.0, 2.0]])
    rank_value = rank(
        scores,
        finished,
        torch.full_like(scores, 10),
        torch.ones(4),
        agreement,
        torch.zeros(2, 8),
        torch.zeros(4, 8),
    )
    assert rank_value.argmax(1).tolist() == [1, 0]
    rank_value = rank(
        scores,
        finished,
        torch.full_like(scores, 10),
        torch.tensor([-5.0, 5.0, -5.0, 5.0]),
        torch.zeros_like(agreement),
        torch.zeros(2, 8),
        torch.zeros(4, 8),
    )
    assert rank_value.argmax(1).tolist() == [1, 1]


def test_checkpoint_and_no_execution():
    torch.manual_seed(516)
    words = vocabulary(["def solve(a):\n    return len(a)", "def solve(s):\n    return len(set(s))"])
    writer = LinkedProgram(words, CONFIG, 48).eval()
    reader = ReverseReader(len(words), 48).eval()
    ck = writer.checkpoint()
    ck.update(architecture="duplex-v1", reader=reader.state_dict(), width=3)
    data = io.BytesIO()
    torch.save(ck, data)
    data.seek(0)
    m = load_contextual(data)
    assert isinstance(m, Duplex)
    prompts = ["去掉重复后有多少个", "给我元素数"]
    expected = propose(writer, reader, prompts, width=3, limit=7)
    assert expected == m.generate(prompts, limit=7)
    assert [a for _, a in expected] == [a for _, a in m.generate(prompts, limit=7)]
    assert expected == [m.generate([q], limit=7)[0] for q in prompts]


def test_synthetic_corruptions_and_matching_gradients():
    rng = Random(98)
    pool = [((5, 7, 9, 11, 13, 15, i + 14), 1) for i in range(30)]
    groups = Partition(range(5, 20), [[i] for i in range(30)], pool)
    context = torch.randn(30, 4 * 48)
    x, z, y, p = paired(rng, list(groups), groups, context, pool, 8, 50)
    assert torch.equal(x[:, 0], torch.full((16,), BOS))
    assert x.eq(EOS).any(1).all()
    assert not p[:8].any()
    assert len(y) == len(z) == 8
    net = ReverseReader(50, 48)
    credible, num, damage, align = net(x, z)
    assert align.shape == (8, 16)
    (credible.mean() + num.mean() + damage.mean() + align.mean()).backward()
    assert all(k.grad is not None for k in net.parameters() if k.requires_grad)

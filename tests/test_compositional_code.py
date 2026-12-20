"""Keep executable task splits clean and verify decoder state, masking and migration."""

import io

import pytest
import torch

from natlife.composition_eval import cases
from natlife.compositional_code import load_contextual, warm_start
from natlife.program_gpu import unrolled_step
from natlife.program_model import BOS, EOS, ProgramN1, lex, vocabulary
from natlife.program_train import compositional_rows, split
from natlife.timeline import batch_text


@pytest.fixture(scope="module", autouse=True)
def threads():
    count = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(count)


def test_all_variants_of_an_unseen_program_excluded():
    previous, old = cases(412)
    evaluation, seen = cases(412, True)
    assert len(previous) == 72 and len(evaluation) == 144
    assert evaluation[: len(previous)] == previous
    assert len(old) == 394 and len(seen) == 682 and old < seen
    queries = {q for q, p in split()[0]}
    rows = list(compositional_rows(True))
    assert len(rows) == len(set(q for q, p, f in rows))
    queries.update(q for q, p, f in rows)
    vocab = set(vocabulary(seen))
    for module, family, target, variants, pick in evaluation:
        assert target not in seen and queries.isdisjoint(variants)
        assert len(variants) == len(set(variants)) == 4
        assert not set(lex(target)) - vocab
        assert len(lex(target)) < 384


def test_new_tokens_keep_existing_weights_and_inference_path():
    torch.manual_seed(73)
    words = vocabulary(["a b c"])
    parent = ProgramN1(words)
    extra = vocabulary(["a b c", "a aa bb f"])
    m = warm_start(parent, extra).eval()
    q, l = batch_text(["计算平均值", "求和"])
    for attr in ("weight", "bias"):
        idx = torch.tensor([extra.index(w) for w in words])
        torch.testing.assert_close(getattr(m.project[1], attr)[idx], getattr(parent.project[1], attr))
    child = warm_start(m, vocabulary(["a b c", "a aa bb f", "9"])).eval()
    indices = [child.words.index(w) for w in extra]
    torch.testing.assert_close(child.presence.weight[indices], m.presence.weight)
    with torch.no_grad():
        memory, _ = m.encode(q, l)
        token = torch.full((2, 1), BOS)
        a, h = m.write_tokens(memory, token)
        b, g = unrolled_step(m, memory, token)
        torch.testing.assert_close(a, b)
        for x, y in zip(h, g, strict=True):
            torch.testing.assert_close(x, y)
        c, _ = m.write_tokens(memory, token, h)
        d, _ = unrolled_step(m, memory, token, g)
        torch.testing.assert_close(c, d)
        m.project[1].weight.zero_()
        m.project[1].bias.fill_(-1)
        m.project[1].bias[EOS] = 1
    buf = io.BytesIO()
    torch.save(m.checkpoint(), buf)
    buf.seek(0)
    assert load_contextual(buf).generate(["求和", "求平均"]) == [("", True), ("", True)]


def test_masked_positions_never_used():
    m = warm_start(ProgramN1(vocabulary(["x"])), vocabulary(["x y"])).eval()
    q, l = batch_text(["x", "y" * 13])
    code, k, v, valid = m.encode(q, l)[0]
    x = torch.full((2, 1), BOS)
    a, _ = m.write_tokens((code, k, v, valid), x)
    b, _ = m.write_tokens((code, k, v.masked_fill(~valid[:, :, None], 1.0e5), valid), x)
    torch.testing.assert_close(a, b)
    loss, _ = m.loss(q, l, torch.tensor([[BOS, 4, EOS]] * 2))
    loss.backward()
    assert torch.isfinite(loss) and m.key.weight.grad.abs().sum() > 0

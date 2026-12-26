import unittest
from random import Random
from types import SimpleNamespace

import torch
from torch import nn

from natlife.day_speech import GATED, Scoped
from natlife.day_speech_course import contrast, fresh
from natlife.native_trace import WIDTH, Predictions
from natlife.native_trace_fit import fingerprint


class Toy(nn.Module):
    def __init__(self):
        super().__init__()
        self.role = nn.Linear(WIDTH, 6)
        self.features = nn.Parameter(torch.randn(8, WIDTH))

    def forward(self, item):
        x = self.features[item.context]
        return Predictions(self.role(x[:, 1]), x, 2 * x, 3 * x)


def sample():
    context = torch.tensor([[0, 3, 4, 5, 0], [0, 3, 1, 6, 7]])
    return SimpleNamespace(parts=torch.stack([context, context], -1), context=context)


class Outer(unittest.TestCase):
    def test_geometry(self):
        with torch.random.fork_rng():
            torch.manual_seed(41)
            net = Scoped(Toy())
            net.train()
            self.assertFalse(net.reader.training)
            item = sample()
            a = net.reader(item)
            b = net(item)
            self.assertTrue(torch.equal(a.role, b.role))
            b.role[:, 0].sum().backward()
            self.assertTrue(all(x.grad is None for x in net.reader.parameters()))
            opt = torch.optim.SGD(net.speech.parameters(), lr=0.01)
            opt.step()
            net.eval()
            c = net(item)
            self.assertFalse(torch.equal(c.role, a.role))
            for k in ("field", "spans", "cue"):
                self.assertTrue(torch.equal(getattr(c, k), getattr(a, k)))
            padded = SimpleNamespace(context=item.context[:1, :4], parts=item.parts[:1, :4])
            torch.testing.assert_close(net(padded).role, c.role[:1], rtol=1e-5, atol=1e-5)

    def test_gated_mixture(self):
        net = Scoped(Toy(), GATED)
        prior = torch.tensor([[60.0, -80.0, -70.0, -70.0, -100.0, 90.0]])
        vote = torch.tensor([[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 50.0]])
        torch.testing.assert_close(net.combine(prior, vote).softmax(-1), prior.softmax(-1))
        override = vote.roll(-2, dims=-1).requires_grad_()
        mixed = net.combine(prior, override)
        self.assertEqual(int(mixed.argmax(-1)), 4)
        torch.testing.assert_close(mixed.exp().sum(-1), torch.ones(1))
        mixed.sum().backward()
        self.assertTrue(torch.isfinite(override.grad).all())

    def test_cosurface(self):
        rng = Random(841)
        for _ in range(500):
            rows = contrast(rng)
            self.assertEqual(
                [x.intent for x in rows], ["withdraw", "withdraw", "skip", "skip", "skip", "event"]
            )
            self.assertTrue(rows[1].text.endswith(rows[0].text))
            self.assertTrue(rows[2].text.endswith(rows[3].text))
            self.assertEqual(rows[-1].answer, rows[0].answer)
            self.assertTrue(all("Y" not in x.text for x in rows))

    def test_reservations(self):
        first = contrast(Random(9))
        protected = {fingerprint(first[3].text)}
        rows = fresh(Random(9), protected)
        self.assertFalse({fingerprint(r.text) for r in rows} & protected)

from random import Random
from unittest import TestCase

import torch

from natlife.plan_program import MAX_ARGS, STRUCTURES, blueprint, paraphrase
from natlife.program_review import Review, beam
from natlife.program_review_train import perturb


class ProgramReviewTests(TestCase):
    def test_training_targets_respect_argument_identity_and_multiplicity(self):
        targets = blueprint(
            "def solve(a, b):\n    for x in b:\n        for i in a: pass\n    return a",
            (" a", "b", "aa", "x"),
        )
        self.assertEqual(targets[:5], [1, 1, 1, 0, 0])
        self.assertEqual(len(targets), 1 + 4 + len(STRUCTURES) * 2)
        self.assertEqual(targets[5], 1)
        self.assertEqual(targets[5 + len(STRUCTURES)], 1)
        for n in (0, MAX_ARGS + 1):
            with self.assertRaises(ValueError):
                blueprint("def solve(" + ",".join("v" + str(i) for i in range(n)) + "): pass", ())
        variants = {paraphrase("写solve(xx, yy)保留顺序", Random(i)) for i in range(50)}
        self.assertGreater(len(variants), 1)
        self.assertTrue(all("xx, yy" in s for s in variants))

    def test_padding_does_not_affect_discriminator(self):
        net = Review(21).eval()
        short = torch.tensor([[1, 4, 5, 9, 8, 2]])
        x = net(short)
        y = net(torch.nn.functional.pad(short, (0, 20)))
        for u, v in zip(x, y, strict=True):
            if u.shape != v.shape:
                v = v[:, : u.size(1)]
            torch.testing.assert_close(u, v, atol=1e-5, rtol=1e-5)

    def test_perturbation_is_bounded_and_keeps_labels_aligned(self):
        rng = Random(53894)
        pool = [((4, 9, 6, 11, 12, 13, 15, 6), 1), ((7, 9, 12, 4, 10), 2)]
        seen = set()
        for _ in range(512):
            src, _ = rng.choice(pool)
            new, (a, b) = perturb(rng, src, pool, 16)
            seen.add(src == new)
            self.assertEqual(src == new, (a, b) == (-1, -1))
            if src != new:
                self.assertTrue(0 < a < b <= len(new) + 2)
                self.assertEqual(src[: a - 1], new[: a - 1])
            self.assertLessEqual(len(new), 384)
        self.assertEqual(seen, {False, True})

    def test_completed_candidate_preserves_score_and_stops_at_eos(self):
        class Tiny:
            words = ["", "", "", "", "a", "b"]
            tok_emb = torch.nn.Embedding(12, 4)

            def planning(self, ids, lengths):
                return (torch.zeros(len(ids), 1),), None, torch.zeros(len(ids), 8)

            def write_tokens(self, memory, prev, state):
                logits = torch.full((len(prev), 1, 6), -16.0)
                logits[:, :, 2] = 8
                if state is None:
                    logits[:, :, 4] = 7
                return logits, (torch.zeros(1, len(prev), 1),)

        outputs, scores, _ = beam(Tiny(), ["abc", "xyz"], width=2, limit=8)
        self.assertTrue(torch.equal(outputs[:, 0], torch.tensor([[1, 2, 0]] * 2)))
        self.assertTrue(torch.equal(outputs[:, 1], torch.tensor([[1, 4, 2]] * 2)))
        self.assertTrue((scores[:, 0] > scores[:, 1]).all())

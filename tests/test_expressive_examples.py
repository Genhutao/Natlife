import random
import unittest
from collections import Counter

from natlife.dialogue_examples import EXAMPLES
from natlife.expressive_examples import batch as draw_batch
from natlife.expressive_examples import samples


class ExpressiveExamplesTest(unittest.TestCase):
    def test_distribution_and_variation(self):
        rng = random.Random(6688)
        seen = {}
        existing = {s for rows in EXAMPLES.values() for s in rows}
        for _ in range(100):
            batch = list(draw_batch(rng))
            self.assertEqual(Counter(k for _, k in batch), {k: 48 for k in EXAMPLES})
            self.assertEqual(len(batch), len(set(batch)))
            for text, intent in batch:
                self.assertNotIn(text, existing)
                self.assertFalse(text.isascii())
                self.assertFalse(any(c.isascii() and c.isalpha() for c in text))
                self.assertLessEqual(len(text), 75)
                self.assertEqual(seen.setdefault(text, intent), intent)
        self.assertGreater(len(seen), 30000)
        self.assertGreater(sum(6 <= len(s) <= 46 for s in seen), 0.98 * len(seen))

    def test_seed(self):
        a, b = random.Random(11), random.Random(11)
        for _ in range(1000):
            text, label = samples(a)
            self.assertIn(label, EXAMPLES)
            self.assertEqual((text, label), samples(b))

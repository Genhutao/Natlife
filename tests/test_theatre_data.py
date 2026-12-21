"""Contract and sampling checks for the role-play corpus only."""

import random
import unittest
from collections import Counter
from itertools import permutations

from natlife import theatre_data as theatre


class TheatreDataTests(unittest.TestCase):
    def test_structure_and_copy_positions(self):
        self.assertEqual(set(theatre.ROLES), {"cat", "knight", "villain", "named"})
        self.assertGreaterEqual(len(theatre.SCENES), 22)
        self.assertEqual(len(set(theatre.SCENES)), len(theatre.SCENES))
        for scene in theatre.SCENES:
            turn = theatre._TURNS[scene]
            with self.subTest(scene=scene):
                self.assertGreaterEqual(len(turn.train), 2)
                self.assertGreaterEqual(len(turn.heldout), 2)
                for prompt in turn.train + turn.heldout:
                    self.assertTrue(prompt.strip())
                    self.assertEqual(prompt.count("#"), int(bool(turn.pool)))
                    self.assertLessEqual(prompt.count("@"), int(bool(turn.pool)))
                for role in theatre.ROLES:
                    replies = theatre.variants_for(role, scene)
                    self.assertIsInstance(replies, tuple)
                    self.assertEqual(len(replies), 4)
                    self.assertEqual(len(set(replies)), 4)
                    for reply in replies:
                        self.assertTrue(reply.strip())
                        self.assertNotIn("@", reply)
                        self.assertEqual(reply.count("#"), int(bool(turn.pool)))
                        self.assertLess(len(reply.replace("#", "字" * 8)), 45)

    def test_disjoint_vocabularies_and_utterances(self):
        vocab = [set(), set()]
        surfaces = [set(), set()]
        for splits in theatre._POOLS.values():
            for split, words in enumerate(splits):
                self.assertEqual(len(words), len(set(words)))
                for word in words:
                    self.assertTrue(0 < len(word) <= 8)
                    self.assertFalse({"#", "@"}.intersection(word))
                vocab[split].update(words)
        self.assertTrue(vocab[0].isdisjoint(vocab[1]))

        # Exhaust both splits, including both positions of two-entity prompts.
        for turn in theatre._TURNS.values():
            for split, prompts in enumerate((turn.train, turn.heldout)):
                pool = theatre._POOLS[turn.pool][split] if turn.pool else ("",)
                for prompt in prompts:
                    if "@" in prompt:
                        pairs = permutations(pool, 2)
                    else:
                        pairs = ((word, "") for word in pool)
                    for partner, other in pairs:
                        text = prompt.replace("#", partner).replace("@", other)
                        self.assertLess(len(text), 66)
                        self.assertNotIn(text, surfaces[split])
                        surfaces[split].add(text)
        self.assertTrue(surfaces[0].isdisjoint(surfaces[1]))

    def test_sampling_uses_the_requested_split_and_entity(self):
        rng = random.Random(417)
        for heldout in (False, True):
            for scene in theatre.SCENES:
                turn = theatre._TURNS[scene]
                prompts = turn.heldout if heldout else turn.train
                pool = theatre._POOLS[turn.pool][heldout] if turn.pool else ("",)
                for role in theatre.ROLES:
                    for _ in range(8):
                        row = theatre.sample_for(rng, role, scene, heldout=heldout)
                        self.assertIsInstance(row, theatre.Scene)
                        self.assertEqual((row.role, row.scene), (role, scene))
                        self.assertIn(row.partner, pool)
                        self.assertIn(row.partner, row.utterance)
                        self.assertEqual(row.variants, theatre.variants_for(role, scene))
                        self.assertFalse({"#", "@"}.intersection(row.utterance))
                        prompt = row.utterance
                        if row.partner:
                            prompt = prompt.replace(row.partner, "#")
                            if prompt not in prompts:
                                self.assertTrue(
                                    any(
                                        other != row.partner and prompt.replace(other, "@") in prompts
                                        for other in pool
                                    ),
                                    row,
                                )
                                continue
                        self.assertIn(prompt, prompts)

    def test_reproducible_balanced_draws(self):
        cells = len(theatre.ROLES) * len(theatre.SCENES)
        for heldout in (False, True):
            rng = random.Random(983)
            repeat = random.Random(983)
            counts = Counter()
            for _ in range(cells * 80):
                row = theatre.sample(rng, heldout=heldout)
                self.assertEqual(row, theatre.sample(repeat, heldout=heldout))
                counts[row.role, row.scene] += 1
            self.assertEqual(len(counts), cells)
            for role in theatre.ROLES:
                for scene in theatre.SCENES:
                    self.assertTrue(40 <= counts[role, scene] <= 120, (role, scene))


if __name__ == "__main__":
    unittest.main()

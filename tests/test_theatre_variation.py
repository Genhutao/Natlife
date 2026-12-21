import unittest
from random import Random

from natlife import theatre_data as data
from natlife.dialogue_state import MAX_NAME
from natlife.theatre_variation import DRILLS, expand
from natlife.timeline import symbols


class ScenePractice(unittest.TestCase):
    def test_new_drills_and_spans_match_training_contract(self):
        self.assertEqual(set(DRILLS), set(data.SCENES))
        rng = Random(2339)
        for name in data.SCENES:
            partners = set()
            for _ in range(100):
                text, partner = expand(rng, name)
                self.assertTrue(text)
                self.assertLessEqual(len(list(symbols(text))), 94)
                self.assertNotRegex(text, r"[()|@#]")
                self.assertIn(partner, text)
                self.assertEqual(bool(partner), bool(data._TURNS[name].pool))
                self.assertLessEqual(len(list(symbols(partner))), MAX_NAME)
                partners.add(partner)
            if data._TURNS[name].pool:
                self.assertGreater(len(partners), 80)

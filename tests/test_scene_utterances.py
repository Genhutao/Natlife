"""Check the training prompt inventory independently of the model."""

import unicodedata
import unittest

from natlife.scene_utterances import PROMPTS

PLAIN = {
    "greeting",
    "reunion",
    "identity",
    "activity",
    "wish",
    "worry",
    "farewell",
    "comfort",
    "interrupt",
    "my_apology",
    "your_apology",
    "confidence",
    "surprise",
    "pause_reason",
    "why_help",
    "adventure",
    "fog",
    "open_box",
    "rain",
    "thanks",
    "goodnight",
}
TARGETED = {
    "my_name",
    "your_name",
    "speaker_me",
    "speaker_other",
    "give",
    "hold",
    "gift",
    "lost",
    "destination",
    "rendezvous",
    "food",
    "relay",
    "story",
    "call",
    "wait",
}


class TestSceneUtterances(unittest.TestCase):
    def test_inventory(self):
        self.assertIsInstance(PROMPTS, dict)
        self.assertEqual(set(PROMPTS), PLAIN | TARGETED)
        for intent, lines in PROMPTS.items():
            with self.subTest(intent=intent):
                self.assertIsInstance(lines, tuple)
                self.assertGreaterEqual(len(lines), 16)

    def test_utterances_and_slots(self):
        for intent, lines in PROMPTS.items():
            for line in lines:
                with self.subTest(intent=intent, line=line):
                    self.assertIsInstance(line, str)
                    self.assertEqual(line, line.strip())
                    self.assertTrue(line.isprintable())
                    self.assertRegex(line, r"[\u4e00-\u9fff]")
                    self.assertNotRegex(line, "[＃＠]")
                    self.assertEqual(line.count("#"), int(intent in TARGETED))
                    self.assertLessEqual(line.count("@"), int(intent in TARGETED))

    def test_target_positions(self):
        for intent in TARGETED:
            with self.subTest(intent=intent):
                lines = PROMPTS[intent]
                self.assertTrue(any("@" not in line for line in lines))
                pairs = [line for line in lines if "@" in line]
                self.assertTrue(any(line.index("#") < line.index("@") for line in pairs))
                self.assertTrue(any(line.index("@") < line.index("#") for line in pairs))

    def test_unique_utterances_ignoring_spacing_and_punctuation(self):
        seen = {}
        for intent, lines in PROMPTS.items():
            for line in lines:
                with self.subTest(intent=intent, line=line):
                    key = "".join(
                        ch for ch in unicodedata.normalize("NFKC", line) if ch.isalnum() or ch in "#@"
                    )
                    self.assertNotIn(key, seen, f"Duplicate of {seen.get(key)}")
                    seen[key] = (intent, line)

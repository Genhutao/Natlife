"""Check the dialogue data in isolation without loading the model."""

from pathlib import Path
from runpy import run_path
from unittest import TestCase

_DATA = run_path(str(Path(__file__).resolve().parents[1] / "natlife" / "dialogue_examples.py"))
_EXAMPLES = _DATA["EXAMPLES"]
_REPLIES = _DATA["REPLIES"]
_INTENTS = set(
    "lonely sad angry anxious happy relieved listen advice silence deny reason "
    "repeat affection understand binary surprise role_keep role_exit identity "
    "companion greet other task_start task_fail task_done imagine".split()
)
_OPTIONAL_REPLIES = {"repeat", "binary", "surprise", "role_keep", "role_exit", "other"}


class DialogueExamplesTests(TestCase):
    def test_intent_coverage(self):
        self.assertEqual(set(_EXAMPLES), _INTENTS)
        self.assertLessEqual(_INTENTS - _OPTIONAL_REPLIES, set(_REPLIES))
        self.assertLessEqual(set(_REPLIES), _INTENTS)

    def test_group_sizes(self):
        for intent, examples in _EXAMPLES.items():
            with self.subTest(intent=intent):
                self.assertIsInstance(examples, tuple)
                self.assertGreaterEqual(len(examples), 18)
        for intent, replies in _REPLIES.items():
            with self.subTest(intent=intent):
                self.assertIsInstance(replies, tuple)
                self.assertEqual(len(replies), 5)

    def test_clean_unique_utterances(self):
        for groups in (_EXAMPLES, _REPLIES):
            seen = set()
            for intent, utterances in groups.items():
                with self.subTest(intent=intent):
                    for utterance in utterances:
                        self.assertIsInstance(utterance, str)
                        self.assertTrue(utterance.strip())
                        self.assertEqual(utterance, utterance.strip())
                        self.assertNotIn(utterance, seen)
                        seen.add(utterance)

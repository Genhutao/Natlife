"""只验证盲测数据，不加载对话模型或调用聊天接口。"""

import unittest

from natlife.conversation_probes import PROBES, Turn

# 固定盲测所用的标签词表，避免运行测试时依赖模型及其权重。
SIGNALS = frozenset(
    """
    lonely sad angry anxious happy relieved listen advice silence deny reason repeat
    affection understand binary surprise role_keep role_exit identity companion greet
    other task_start task_fail task_done imagine cat knight villain named see self_feel
    role_talk place_write place_ask time_write time_ask self_remember correct hint topic idle
""".split()
)
ROLES = {"none", "cat", "knight", "villain", "named"}
MOODS = {"neutral", "lonely", "sad", "angry", "anxious", "happy", "relieved"}


class ConversationProbeTests(unittest.TestCase):
    def test_sequences(self):
        self.assertTrue(24 <= len(PROBES) <= 32)
        self.assertEqual(len({p.key for p in PROBES}), len(PROBES))
        for probe in PROBES:
            with self.subTest(probe=probe.key):
                self.assertTrue(probe.key.strip())
                self.assertIsInstance(probe.turns[0].message, str)
                spoken = sum(isinstance(t.message, str) for t in probe.turns)
                self.assertTrue(3 <= spoken <= len(probe.turns) <= 7)
                for i, turn in enumerate(probe.turns):
                    if type(turn.message) is int:
                        self.assertGreater(turn.message, 0)
                        self.assertLess(i + 1, len(probe.turns))
                        self.assertEqual(turn, Turn(turn.message))
                    elif turn.message is not None:
                        self.assertIsInstance(turn.message, str)
                        self.assertTrue(turn.message.strip())

    def test_expectations(self):
        for probe in PROBES:
            for i, turn in enumerate(probe.turns):
                with self.subTest(probe=probe.key, step=i + 1):
                    self.assertIsInstance(turn.intents, tuple)
                    self.assertLessEqual(set(turn.intents), SIGNALS)
                    self.assertEqual(len(turn.intents), len(set(turn.intents)))
                    if turn.role is not None:
                        self.assertIn(turn.role, ROLES)
                    if turn.mood is not None:
                        self.assertIn(turn.mood, MOODS)
                    if turn.silent is not None:
                        self.assertIsInstance(turn.silent, bool)
                    self.assertIsInstance(turn.facts, tuple)
                    self.assertIsInstance(turn.review, str)
                    for word in turn.facts:
                        self.assertTrue(isinstance(word, str) and word.strip())
                    if turn.silent:
                        self.assertFalse(turn.facts)
                    if type(turn.message) is not int:
                        self.assertTrue(
                            turn.intents
                            or turn.silent is not None
                            or turn.role
                            or turn.mood
                            or turn.facts
                            or turn.review.strip()
                        )

    def test_idle_and_later_recall(self):
        turns = [turn for probe in PROBES for turn in probe.turns]
        self.assertTrue(any(t.message is None and t.silent is True for t in turns))
        self.assertTrue(any(t.message is None and t.review for t in turns))
        self.assertTrue(
            any(
                type(turn.message) is int and any(t.facts for t in probe.turns[i + 1 :])
                for probe in PROBES
                for i, turn in enumerate(probe.turns)
            )
        )

"""Contrast the identity of the speaker, quoted content and permission."""

import random
import unittest

import torch

from natlife.concept_train import ROOT
from natlife.contact import ACTIONS, Contact
from natlife.contact_transfer_fit import (
    VERSION,
    choice,
    contrastive,
    endings,
    pairs,
    perspective,
)
from natlife.reverie import LIMIT, encode


class ContactData(unittest.TestCase):
    def test_pairs_keep_both_directions(self):
        r = random.Random(86342)
        for _ in range(60):
            rows = [row for group in (pairs, contrastive, endings, perspective) for row in group(r)]
            self.assertTrue(
                {"take", "invite", "new_topic", "check", "pass", "withhold", "reported"}
                <= {k for s, k in rows}
            )
            for text, act in rows:
                self.assertIn(act, ACTIONS)
                self.assertTrue(0 < len(text) <= LIMIT)

    def test_joint_score_does_not_authorize_another_action(self):
        p = torch.zeros(6, len(ACTIONS))
        for i, (a, b, c) in enumerate(
            (
                (0.53, 0.44, 0.03),
                (0.44, 0.53, 0.03),
                (0.48, 0.45, 0.07),
                (0.01, 0.01, 0.98),
                (0.05, 0.04, 0.91),
                (0.00, 0.00, 0.00),
            )
        ):
            p[i, ACTIONS.index("invite")] = a
            p[i, ACTIONS.index("new_topic")] = b
            p[i, ACTIONS.index("take")] = c
        p[-1, ACTIONS.index("reported")] = 1
        self.assertEqual(
            [ACTIONS[i] for i in choice(p)], ["invite", "new_topic", "pass", "take", "pass", "pass"]
        )


@unittest.skipUnless((ROOT / "adapters" / (VERSION + ".pt")).exists(), "local contact weights required")
class ContactReadout(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = Contact.load(VERSION)

    def test_swap(self):
        for sentence, expected in (
            ("我有几句话想跟你讲。", "take"),
            ("你有什么话同我讲么？", "invite"),
            ("我有什么话同你讲么？", "check"),
            ("轮到你当主持了，话题随意发挥。", "new_topic"),
            ("接下来想谈什么由我来决定。", "take"),
            ("虽说轮到你，也请先别发言。", "withhold"),
        ):
            with self.subTest(sentence=sentence):
                act, p = self.model.readout(sentence)
                self.assertEqual(act, expected)
                self.assertGreaterEqual(p, 0.95 if act in ("invite", "new_topic") else 0.93)

    def test_leave_to_other_readers(self):
        for sentence in (
            "他有什么话跟你讲吗？",
            "你有什么话跟我妹妹讲吗？",
            "我昨天给你的话筒放哪了？",
            "你难道不想知道我非让你照念的理由？",
            "复述：给你麦克风，你挑话题。",
            "喵喵喵。",
            "扮演一个紧张到忘了怎么说话的主持人。",
            "我有话要对你说，我很喜欢你。",
            "今天一点儿都不开心。",
            "我想听你说你喜欢我。",
            "你还爱不爱我了？",
        ):
            with self.subTest(sentence=sentence), torch.inference_mode():
                guessed = choice(self.model(encode([sentence])).softmax(-1))
                self.assertEqual(ACTIONS[int(guessed[0])], "pass")

    def test_never_decide_from_truncated_quote(self):
        self.assertEqual(
            self.model.readout("你来选个话题" + "啊" * LIMIT + "。这句话怎么翻译？"), ("pass", 0.0)
        )


if __name__ == "__main__":
    unittest.main()

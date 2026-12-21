"""Small shape and ablation tests use fresh weights, not review results as labels."""

import unittest
from datetime import date, timedelta
from random import Random

import torch

from natlife.fact_exercises import Exercise, sample
from natlife.fact_model import Facts, fact_loss
from natlife.fact_session import Book
from natlife.fact_train import batch
from natlife.timeline import batch_text, decode


class ReadTests(unittest.TestCase):
    def setUp(self):
        self.today = date(2026, 2, 5)
        self.model = Facts(32).eval()

    def test_offsets_survive_byte_fallback(self):
        row = Exercise("location", ("我把☕放在纸盒里。", "还有一个篮子。"), "在哪儿？", ((0, 5, 7),))
        x, q, d, y, p, l = batch([row])
        seq = x[0].flatten()
        i = p[0, 0]
        self.assertEqual(decode(seq[i : i + 1 + l[0, 0]].tolist()), "纸盒")
        self.assertEqual(y.item(), 2)

    def test_updated_book_is_immutable_and_one_day_is_not_a_turn(self):
        blank = Book(capacity=4, recent=1, compact=2)
        b = blank.add(self.model, "我周一上午去了美术馆。", self.today, 1)
        b2 = b.add(self.model, "今天很冷。", self.today, 3)
        self.assertEqual(len(blank.notes), 0)
        self.assertGreater(len(b.notes[0].key), 2)
        self.assertEqual(len(b2.notes[0].key), 2)
        self.assertEqual(b2.notes[-1].turn, 3)
        self.assertGreater(b.notes[0].size, b2.notes[0].size)
        self.assertEqual(len(b2.available(self.today + timedelta(days=31))), 2)
        self.assertFalse(b2.available(self.today + timedelta(days=32)))
        self.assertFalse(
            b2.recall(self.model, "前几天我做了啥？", self.today + timedelta(days=32)).words
        )
        with self.assertRaises(ValueError):
            b2.add(self.model, "新的记录", self.today, 3)
        with self.assertRaises(ValueError):
            b2.add(self.model, "其他记录", self.today - timedelta(days=1), 4)
        for k in range(4, 9):
            b2 = b2.add(self.model, "今天又下雨了。", self.today, k)
        self.assertEqual([n.turn for n in b2.notes], [5, 6, 7, 8])

    def test_same_turn_written_in_batch_or_individually(self):
        a, b = "一人在沙发上看书。", "我去书店取字典然后顺路买了咖啡。"
        first = self.model.write(batch_text([a])[0])
        both = self.model.write(batch_text([a, b])[0])
        self.assertTrue(torch.allclose(first.key[0], both.key[0, : first.key.shape[1]], atol=0.00001))

    def test_backward_all_kinds_including_all_missing(self):
        rng = Random(131)
        for rows in (
            [sample(rng, True) for _ in range(4)],
            [Exercise("test", ("去了公园", "没去商场"), "带了什么？", ())],
        ):
            x, q, d, y, p, l = batch(rows)
            out = self.model(x, q, d)
            self.assertEqual(out.start.shape, (len(rows), 2, x.size(1) * x.size(2)))
            self.assertTrue((out.start.masked_select((x < 8).flatten(1)[:, None]) == -10000).all())
            loss = fact_loss(out, y, p, l)
            self.assertTrue(torch.isfinite(loss))
            loss.backward()
            self.assertTrue(
                all(torch.isfinite(t.grad).all() for t in self.model.parameters() if t.grad is not None)
            )
            self.model.zero_grad(set_to_none=True)

    def test_padding_does_not_change_question_or_memory(self):
        row = Exercise("fake", ("他去了书店。", "手帕放在茶几上。"), "他去哪了？", ())
        padding = Exercise(
            "fake", ("我有一个漂亮的小盒子，里面有一包围棋子。",) * 4, "我的小盒子里都有些什么来着？", ()
        )
        alone = self.model(*batch([row])[:3])
        paired = self.model(*batch([row, padding])[:3])
        self.assertTrue(torch.allclose(alone.kind[0], paired.kind[0], atol=0.0001))
        self.assertTrue(torch.allclose(alone.mix[0], paired.mix[0, :2], atol=0.0001))


if __name__ == "__main__":
    unittest.main()

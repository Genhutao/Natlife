"""Deterministic joint curriculum invariants, without model files or network access."""

from collections import Counter
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase

import torch
from torch import nn

from natlife.joint_course import (
    Batch,
    continuity,
    contrast_locations,
    draw_distinct,
    twins,
)
from natlife.joint_eval import ablations, score_generation
from natlife.joint_fit import large_loss, persist, recover
from natlife.joint_scenes import causal, reviewed, split
from natlife.scene_batch import merge, scene_loss


class Selector:
    def __init__(self):
        self.past = []

    def remember(self, stream):
        self.lines = list(stream)
        return SimpleNamespace(indices=(1, 3))

    def recall(self, memory, past):
        self.past.append(past)
        return (1,) if len(past) == 1 else (1, 3)


def story():
    return dict(
        uid="a",
        family="role",
        retained=[1, 3],
        evidence={"1": "新队长是罗星。", "3": "罗星负责值班。"},
        questions=[
            dict(q="新队长叫什么？", expected="罗星", sources=[1]),
            dict(q="队长负责什么？", expected="值班", sources=[1, 3]),
        ],
        track=[
            dict(arrivals=[1], active=[1], complete=True),
            dict(arrivals=[3], active=[1, 3], complete=True),
        ],
    )


class ExampleTests(TestCase):
    def test_admit_before_question_then_cumulative(self):
        s = Selector()
        kept, track = causal(s, list("abcde"), ["q", "r"])
        self.assertEqual(kept, [1, 3])
        self.assertEqual(s.lines, list("abcde"))
        self.assertEqual(s.past, [("q",), ("q", "r")])
        self.assertEqual(track[1]["arrivals"], [3])
        self.assertEqual(track[1]["active"], [1, 3])
        s.recall = lambda *_: (2,)
        with self.assertRaises(ValueError):
            causal(s, "abcde", ["q"])

    def test_unsafe_grades_and_truncation(self):
        turns = [{"u": "a", "a": "b"}, {"u": "c", "a": "d"}]
        self.assertEqual(reviewed("studio1", turns, '{"keep":1,"quality":4,"total":2}'), turns[:1])
        for mark in [
            None,
            "{}",
            '{"keep":1,"quality":3,"total":2}',
            '{"keep":true,"quality":4,"total":2}',
            '{"keep":3,"quality":5,"total":2}',
            '{"keep":1,"quality":5,"total":1}',
        ]:
            self.assertEqual(reviewed("studio2", turns, mark), [])

    def test_split_disjoint_across_groups(self):
        records = [
            dict(source="studio2", opening=str(i), family=label)
            for i in range(14)
            for label in ("a", "b")
        ]
        records.append(dict(source="studio2", opening="0", family="z", part="excluded"))
        split(records)
        self.assertEqual(records[-1]["part"], "excluded")
        left = {r["opening"] for r in records if r["part"] == "train"}
        right = {r["opening"] for r in records if r["part"] == "dev"}
        self.assertTrue(left and right and not left & right)

    def test_swaps_do_not_edit_questions(self):
        rec = story()
        t = twins(rec, {("role", 0): ["冰凌"]}, Random(144))
        self.assertEqual({x.answer for x in t}, {"冰凌", "罗星"})
        self.assertEqual(t[0].question, t[1].question)
        self.assertNotEqual(t[0].events, t[1].events)
        self.assertEqual(continuity(rec)[1], dict(u="罗星负责值班。\n队长负责什么？", a="值班"))
        self.assertEqual(continuity(rec, blank=["?", "?"])[0]["u"], "新队长叫什么？")
        rec["track"][0]["complete"] = False
        self.assertIsNone(twins(rec, {("role", 0): ["冰凌"]}, Random(144)))

    def test_deletion_replays_entire_prefix(self):
        logs = []

        def generate(client, batch, **kw):
            logs.extend([tuple(x["content"] for x in row) for row in batch])
            return ["S" + str(len(row)) for row in batch]

        rows = ablations(None, [story()], generate)
        self.assertEqual(len(rows), 2)
        self.assertTrue(all(row["erased"] == row["retained"] for row in rows))
        self.assertTrue(all("S1" == log[1] for log in logs if len(log) > 1))
        self.assertEqual(logs.count(("新队长叫什么？", "S1", "队长负责什么？")), 2)
        self.assertTrue(all(x not in log for log in logs for x in ("罗星", "值班")))
        rows[1].update(retained="值班。", erased="还不知道。")
        scores = score_generation(rows)
        self.assertEqual(scores["multisource"]["right_and_withdrawn"], 1)
        self.assertEqual(scores["all"]["all_right"], 0)

    def test_duplicate_first_observation(self):
        blocked = set()
        keys = lambda group: group
        first = lambda i: ("a", "b") if i < 3 else ("x", "y")
        self.assertEqual(list(draw_distinct(first, 2, blocked, keys)), [("a", "b"), ("x", "y")])
        with self.assertRaises(ValueError):
            list(draw_distinct(first, 1, blocked, keys))


class Tiny(nn.Module):
    def __init__(self):
        super().__init__()
        self.config = SimpleNamespace(dropout=0.0)
        self.gradient_checkpointing = False
        self.embedding = nn.Embedding(23, 6)
        self.lm_head = nn.Linear(6, 23)

    def forward(self, x, use_live_memory):
        return {"logits": self.lm_head(torch.tanh(self.embedding(x).cumsum(1) * 0.01))}


class ObjectiveTests(TestCase):
    def test_chunked_forward_backward(self):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(2)
            model = Tiny().eval()
        a = ([1, 2, 19, 3], [10, 5])
        b = ([*a[0], 10, 4, 2] + [8] * 650 + [3], [11, 12] * 134 + [5])
        row = merge([a, b])
        baseline = scene_loss(model, [row], 0)
        g = torch.autograd.grad(baseline, tuple(model.parameters()))
        alt = large_loss(model, row)
        torch.testing.assert_close(baseline, alt, atol=2e-6, rtol=0)
        for x, y in zip(g, torch.autograd.grad(alt, tuple(model.parameters())), strict=True):
            torch.testing.assert_close(x, y, atol=3e-6, rtol=1e-5)
        self.assertFalse(model.lm_head._forward_pre_hooks)
        self.assertFalse(model.training or model.gradient_checkpointing)
        with torch.inference_mode():
            torch.testing.assert_close(baseline, large_loss(model, row), atol=2e-6, rtol=0)

    def test_first_divergence_uses_flattened_offsets(self):
        def row(x, y):
            return merge([([1, 3], [11, x, 5]), ([1, 3, 11, x, 4, 2, 3], [y, 5])])

        a, b = row(9, 14), row(10, 17)
        self.assertEqual(contrast_locations([a, b], [True, True]), ((1, 6, 9, 10), (3, 8, 14, 17)))
        with self.assertRaises(ValueError):
            contrast_locations([a, a], [False, True])

    def test_checkpoint_reproduces_adam_next_step(self):
        def advance(p, opt):
            opt.zero_grad()
            ((p - torch.rand_like(p)) ** 2).sum().backward()
            opt.step()

        with TemporaryDirectory() as root, torch.random.fork_rng(devices=[]):
            torch.manual_seed(312)
            path = Path(root) / "state.pt"
            spec = dict(rank=4, course=Counter(a=1))
            p = nn.Parameter(torch.ones(5))
            opt = torch.optim.AdamW([p], lr=0.1, foreach=False)
            advance(p, opt)
            trace = [dict(kind="text")]
            seq = [Batch("text", ()), Batch("text", ())]
            persist(path, spec, [p], opt, trace, 9.25)
            advance(p, opt)
            target = p.detach().clone()
            with self.assertRaises(ValueError):
                recover(path, dict(spec, rank=8), [p], opt, seq)
            with self.assertRaises(ValueError):
                recover(path, spec, [p], opt, [Batch("links", ())])
            restored = nn.Parameter(torch.zeros(5))
            new = torch.optim.AdamW([restored], lr=0.01, foreach=False)
            self.assertEqual(recover(path, spec, [restored], new, seq), (trace, 9.25))
            advance(restored, new)
            torch.testing.assert_close(target, restored, rtol=0, atol=0)
            persist(path, spec, [restored], new, trace, 11.5)

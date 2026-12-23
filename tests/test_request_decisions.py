"""No refusals scored as solutions and no executions scored as understanding alone."""

import unittest
from dataclasses import replace
from fractions import Fraction
from types import SimpleNamespace
from unittest.mock import patch

import torch

from natlife.action_cue import ActionCue
from natlife.action_follow import follow, observe_action
from natlife.action_voice import ActionVoice
from natlife.concept_train import ROOT
from natlife.impulse_session import Context, Flow
from natlife.quantity_machine import Machine
from natlife.request_program import Incomplete, Program, compile_program, execute
from natlife.request_session import Tasks


def speaker(role="none"):
    return SimpleNamespace(
        simulation=None,
        suspended=None,
        delayed=None,
        floor_action="pass",
        turn=1,
        request_record=None,
        disposition=None,
        active_role=role,
        motive_state=None,
        live_flow=None,
        _origin=lambda k: 1,
    )


def run_turn(model, c, text, now=10.0, ablate=""):
    p = model.propose(c, text, 3, c.turn, now=now, ablate=ablate)
    if p:
        c.request_record = p.record
        c.disposition = p.disposition
        c.turn += 1
    return p


def guard():
    return patch("natlife.request_session.execute", side_effect=AssertionError("unexpected calculation"))


class ParserTests(unittest.TestCase):
    def test_unassigned_material_is_not_a_binary_request(self):
        row = SimpleNamespace(tokens=("number", "plus", "out", "out", "number"), act="compute")
        with self.assertRaises(Incomplete):
            compile_program("7+4+2", row)
        with self.assertRaises(Incomplete):
            compile_program("7+丢失2", row)
        row.tokens = ("number", "plus", "number")
        with self.assertRaises(Incomplete):
            compile_program("1+2+3", row)

    def test_null_operand_or_missing_reference(self):
        row = SimpleNamespace(tokens=("number", "plus"), act="compute")
        with self.assertRaises(Incomplete):
            compile_program("1+", row)
        row = SimpleNamespace(tokens=("plus", "number"), act="carry")
        with self.assertRaises(LookupError):
            compile_program("+6", row)

    def test_corrupt_transition_cannot_pass(self):
        m = Machine("", 1)
        m.table = {(1, 2, 0, 0): (4, 0)}
        with self.assertRaises(ArithmeticError):
            execute(m, Program((Fraction(1), Fraction(2), "plus"), (), "plus"))


@unittest.skipUnless((ROOT / "adapters" / "n1_willingness_carry.pt").is_file(), "local N1 weights")
class Decisions(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.tasks = Tasks.load(Machine.load())

    def test_order_and_sign(self):
        for s, expected in [
            ("8×(2+5)", 56),
            ("3+5+11", 19),
            ("五减十", -5),
            ("四乘以九", 36),
            ("4**3", 64),
            ("1.5+2.5", 4),
            ("7/2", Fraction(7, 2)),
            ("591280＋4208", 595488),
        ]:
            with self.subTest(s=s):
                a = run_turn(self.tasks, speaker(), s)
                self.assertIsNotNone(a)
                self.assertTrue(a.operation["verified"], a)
                self.assertEqual(a.record.result, expected)

    def test_recent_choice_changes_behavior_not_the_proposal(self):
        c = speaker("cat")
        run_turn(self.tasks, c, "傲娇一点")
        same = SimpleNamespace(**vars(c))
        gone = SimpleNamespace(**vars(c))
        with guard():
            p = run_turn(self.tasks, c, "六乘以九等于多少", now=11.0)
            self.assertIn(p.operation["action"], ("tease", "decline"))
            self.assertEqual(p.sources, (1, 2, 3))
            self.assertIsNone(p.record.result)
            why = run_turn(self.tasks, c, "为什么不给我算", now=13.0)
            self.assertEqual(why.operation["action"], "why")
            self.assertEqual(why.operation["expression"], p.operation["expression"])
        direct = run_turn(self.tasks, same, "六乘以九等于多少", now=11.0, ablate="disposition")
        self.assertEqual(direct.record.program, p.record.program)
        self.assertEqual(direct.record.result, 54)
        self.assertNotIn(2, direct.sources)
        self.assertEqual(run_turn(self.tasks, gone, "六乘以九等于多少", now=670.0).record.result, 54)
        renewed = run_turn(self.tasks, c, "现在可以算了", now=14.0)
        self.assertEqual(renewed.record.result, 54)
        self.assertIn(3, renewed.sources)
        self.assertEqual(run_turn(self.tasks, c, "再加七", now=16.0).record.result, 61)

    def test_declining_gives_no_usable_total(self):
        c = speaker("villain")
        with guard():
            p = run_turn(self.tasks, c, "73+61是多少，不想算也没事")
            self.assertEqual(p.operation["action"], "decline")
            self.assertIsNone(p.record.result)
            q = run_turn(self.tasks, c, "再加上八")
            self.assertEqual(q.operation["action"], "unresolved")
            self.assertFalse(q.operation["verified"])

    def test_distinguish_offer_explanation_and_answer(self):
        with guard():
            for text, intent in (
                ("先别算，6×49，我让你干嘛？", "describe"),
                ("你愿不愿意算，8x31", "offer"),
                ("先别回答，五加八", "quiet"),
                ("请你不要给答案，5乘以8", "ack"),
            ):
                with self.subTest(text=text):
                    p = run_turn(self.tasks, speaker(), text)
                    self.assertIsNotNone(p)
                    self.assertEqual(p.operation["action"], intent)
                    self.assertFalse(p.operation["executed"])
                    self.assertTrue(p.operation["recognized"])
                    self.assertEqual(bool(p.text), intent != "quiet")
            for text in (
                "复述：82+16等于几",
                "你叫啥",
                "我今天吃了面",
                "你想知道我为什么让你算吗",
                "我难受",
                "昨天我去了哪里",
            ):
                with self.subTest(text=text):
                    self.assertIsNone(run_turn(self.tasks, speaker(), text))

    def test_no_leak_or_role_carry(self):
        c = speaker()
        run_turn(self.tasks, c, "63+8")
        self.assertIsNone(self.tasks.propose(c, "你叫什么", 3, 1, now=11.0))
        self.assertIsNone(self.tasks.propose(c, "想知道我让你照念的理由吗", 3, 1, now=11.0))
        for day, tm, role in ((3, 12.0, "cat"), (4, 13.0, "none"), (3, 615.0, "none")):
            c.active_role = role
            msg = self.tasks.propose(c, "再乘以十", day, 1, now=tm)
            self.assertIsNone(msg.record)
            self.assertNotIn(2, msg.sources)
            self.assertFalse(msg.operation["executed"])
        c.floor_action = "quiet"
        self.assertIsNone(self.tasks.propose(c, "85+29", 3, 1, now=18.0))

    def test_damaged_verify(self):
        c = speaker()
        with patch.object(self.tasks.machine, "compute", return_value=None):
            msg = run_turn(self.tasks, c, "8+19")
        self.assertEqual(msg.operation["action"], "unverified")
        self.assertFalse(msg.operation["verified"])
        self.assertIsNone(msg.record.result)


@unittest.skipUnless((ROOT / "adapters" / "n1_action_direction.pt").is_file(), "local N1 weights")
class ActionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.system = SimpleNamespace(
            action_cue=ActionCue.load("n1_action_direction"), action_voice=ActionVoice.load()
        )

    def test_variation_guess_retraction_and_expiration(self):
        f = Flow.start(0.0)
        c = speaker()
        c.system = self.system

        def observe(out):
            nonlocal f
            trail = observe_action(f, 3, c, out, c.turn * 1.0)
            f = replace(f, context=Context(turn=c.turn, day=3), actions=trail)

        def next_say(text):
            p = follow(c, text, 3, f, c.turn, now=c.turn + 0.5)
            self.assertIsNotNone(p, text)
            c.turn += 1
            observe(dict(text=p.text, operation=p.report(), style="action_follow"))
            return p

        observe(dict(text="湖🪷", style="verbatim", operation=dict(operation="span")))
        self.assertFalse(any(isinstance(k, str) for k in f.actions[0].operand))
        p = next_say("你不好奇我让你跟着念的原因吗？")
        self.assertIn("湖🪷", p.text)
        self.assertEqual(p.sources, (1, 2))
        self.assertEqual(next_say("喵呜～").angle, "meow_pending")
        self.assertEqual(next_say("你猜猜").angle, "guess_copy")
        self.assertEqual(f.actions[0].told, 0)
        self.assertEqual(next_say("不对").intent, "deny_guess")
        self.assertEqual(next_say("我就是想逗你玩的").why, "playful")
        self.assertEqual(next_say("我这么做的原因你还记得吗").sources, (1, 6, 7))
        self.assertEqual(next_say("我没这么说").intent, "retract")
        self.assertEqual(f.actions[0].told, 0)
        for day, tm in [(4, 12.0), (3, 731.0)]:
            absent = follow(c, "你为什么要复述", day, f, 0, now=tm)
            self.assertEqual(absent.angle, "missing")
            self.assertEqual(absent.sources, (9,))

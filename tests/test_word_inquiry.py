"""Real channel selection, interruptions and the lifetime of a quoted offer."""

import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace as Obj

import torch

from natlife.impulse_session import Context, Flow, observe
from natlife.joint_session import Notion
from natlife.verbatim import Tape
from natlife.word_inquiry import Inquiry
from natlife.word_inquiry_session import channels, propose
from natlife.word_sharing_binding import load
from natlife.word_sharing_session import locate


def setup():
    flow = replace(
        Flow.start(10.0),
        context=Context(day=439, turn=5),
        notions=(Notion(5, 10.0, "none", "talk", witnesses=(1, 4, 5)),),
    )
    tape = Tape().record("那我呢？", "走吧，我们去看日落。", 439, 5)
    return Obj(live_flow=flow, turn=5, tape=tape, active_role="none", system=Obj(inquiry=True))


def send(c, **kwargs):
    out = dict(tick=True, text="带件外套吧。", ended=True, voluntary=True, sources=[2, 5])
    decision = Obj(state=c.live_flow.state, act="stay", confidence=1, depth=0)
    return observe(Obj(advance=lambda *_: decision), c.live_flow, c, 439, {**out, **kwargs}, 35.0)


class Channels(unittest.TestCase):
    def test_volatile(self):
        c = setup()
        self.assertEqual(channels(c, 439, 12), (c.tape.request, c.tape.answer, False))
        self.assertEqual(channels(c, 440, 12), ((), (), False))
        self.assertEqual(channels(c, 439, 190), ((), (), False))
        c.turn += 1
        self.assertEqual(channels(c, 439, 12), ((), (), False))

    def test_no_proposal_or_incomplete(self):
        c = setup()
        self.assertFalse(send(c, voluntary=False).sends)
        self.assertFalse(send(c, ended=False).last_send)
        self.assertFalse(send(c, corrected=True).last_send)
        self.assertFalse(send(c, text="字" * 385).last_send)
        self.assertEqual(send(c).send_refs, (2, 5))
        self.assertNotIn("last_send", send(c).public())
        self.assertNotIn("send_refs", send(c).public())
        c.live_flow = send(c)
        self.assertEqual(channels(c, 439, 193), ((), tuple(map(ord, "带件外套吧。")), True))
        self.assertEqual(channels(c, 439, 216), ((), (), True))

    def test_one_referenced_read_preserves_focus_without_touching_the_value(self):
        c = setup()
        v = Obj(actor=0, phase="offered", strength=lambda *_: 0.5)
        last = Notion(4, 6, "none", "meal", portion=v)
        read = Notion(5, 10, "none", "talk", origin=4, meaning="last_answer", witnesses=(1, 4, 5))
        c.live_flow = replace(c.live_flow, notions=(last, read))
        self.assertEqual(locate(c, 439, 13, 0)[1][-1], "focus")
        self.assertEqual(locate(c, 439, 13, 1)[1][-1], "none")
        c.live_flow = replace(c.live_flow, notions=(last, replace(read, witnesses=(5,))))
        self.assertEqual(locate(c, 439, 13, 0)[1][-1], "dormant")
        c.turn = 6
        c.live_flow = replace(
            c.live_flow, context=Context(day=439, turn=6), notions=(last, read, replace(read, turn=6))
        )
        self.assertEqual(locate(c, 439, 13, 0)[1][-1], "dormant")


@unittest.skipUnless(
    (Path(__file__).parents[1] / "natlife/adapters/n1_word_inquiry_addresses.pt").exists(),
    "local N1 weights",
)
class InquiryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)
        cls.system = Obj(
            inquiry=Inquiry.load("n1_word_inquiry_transfer"),
            sharing=load("n1_word_sharing_commit", "n1_word_sharing_context"),
        )
        cls.system.inquiry.addresses = Inquiry.load("n1_word_inquiry_addresses")

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def setUp(self):
        self.c = setup()
        self.c.system = self.system

    def query(self, text, now=12):
        return propose(self.c, text, 439, 0, now)

    def test_actual_sources(self):
        received = self.query("你刚才说了什么")
        self.assertIn("去看日落", received.text)
        self.assertEqual(received.sources, (1, 4, 5, 6))
        request = self.query("上一句我说了什么")
        self.assertIn("那我呢", request.text)
        self.assertEqual(request.sources, (5, 6))
        self.assertIsNone(self.query("我说什么你说什么"))
        self.assertIsNone(self.query("复述：我也要吃！"))
        self.assertIsNone(self.query("你说什么就是什么"))
        self.c.live_flow = send(self.c)
        after = self.query("你说什么来着", 40)
        self.assertIn("外套", after.text)
        self.assertNotIn("日落", after.text)
        self.assertTrue(after.details["voluntary_source"])
        self.assertEqual(after.sources, (2, 5, 6))
        self.assertEqual(self.query("你刚刚说了什么", 224).details["angle"], "uncertain")

    def test_no_world_update(self):
        for who, actor in (("我", "guest"), ("你", "host"), ("小猫", "animal")):
            answer = self.query(who + "可以吃巧克力吗")
            self.assertEqual(answer.details["owner"], actor)
            self.assertIn("巧克力", answer.text)
            self.assertIsNone(answer.witness)
        self.assertIsNone(self.query("我也想吃"))
        self.assertIsNone(self.query("为什么不给我吃"))

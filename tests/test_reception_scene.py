"""Exercise on-host learned heads and the non-renewing concept memory."""

import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace as Obj

import torch

from natlife.growth_memory import Growth
from natlife.impulse_session import Context, Flow
from natlife.joint_session import Notion
from natlife.reception_appraisal_session import prior
from natlife.reception_binding import Support, lookup, observe
from natlife.reception_source import Interest, identity
from natlife.word_sharing_binding import Portion, load
from natlife.word_sharing_session import locate, offered, propose


def record(t, label, name, earlier=False):
    return Support(identity(name) if name else None, label, t, 10 * t, earlier)


class Boundaries(unittest.TestCase):
    def test_personal(self):
        a, b = identity("甲"), identity("乙")
        v = (record(1, 2, "甲"), record(2, 1, None), record(3, 1, "乙"), record(4, 1, "甲"))
        self.assertEqual(lookup(v, a, False).turn, 4)
        self.assertEqual(lookup(v, a, True).turn, 1)
        self.assertEqual(lookup(v, None, False).turn, 2)
        self.assertEqual(lookup(v, b, False).turn, 3)
        self.assertIsNone(lookup(v, b"", False))
        self.assertIsNone(lookup(v, identity("丙"), False))
        self.assertEqual(lookup(v[:2], b"", False).turn, 1)
        then = record(6, 2, None, True)
        self.assertTrue(lookup((then,), None, True).past)
        self.assertIsNone(lookup((then,), None, False))

    def test_witness(self):
        v = (record(1, 2, "甲"), record(2, 1, None))
        f = replace(Flow.start(5), context=Context(turn=2, day=100), support=v)
        c = Obj(
            turn=3,
            active_role="none",
            witness=Interest("report", "peer", 0.999, "unknown", "listen", identity("乙")),
        )
        out = dict(outgoing=True, text="嗯。", ended=True, operation={"intent": "support"})
        self.assertEqual(observe(f, c, 100, out, 30)[-1].key, identity("乙"))
        self.assertEqual(observe(f, c, 100, dict(out, ended=False), 30), v)
        self.assertEqual(observe(f, c, 101, dict(out, outgoing=False), 30), ())
        self.assertEqual(observe(f, c, 100, dict(out, outgoing=False), 302), ())
        c.witness = Interest("read", "both", 1.0, "unknown", "unknown", b"")
        self.assertEqual(observe(f, c, 100, out, 30), v)
        c.witness = Interest("report", "peer", 1.0, "unknown", "advice", None)
        self.assertEqual(observe(f, c, 100, out, 30), v[1:])

    def test_quote_is_not_another_compliment(self):
        q = Notion(1, 1.5, "cat", "talk", appraisal="cute")
        z = Notion(2, 4.1, "cat", "talk", appraisal="read", witnesses=(1, 2))
        f = replace(Flow.start(0), context=Context(turn=2, day=1, role="cat"), notions=(q, z))
        c = Obj(live_flow=f, turn=2, active_role="cat")
        self.assertEqual(prior(c, 1, 8), (1, ("cute", "present")))
        self.assertEqual(prior(c, 1, 100), (1, ("cute", "faded")))
        self.assertEqual(prior(c, 1, 169), (0, ("none", "absent")))
        c.live_flow = replace(f, notions=(q, replace(z, appraisal="withdraw")))
        self.assertEqual(prior(c, 1, 8), (0, ("none", "absent")))


@unittest.skipUnless(
    (Path(__file__).parents[1] / "natlife/adapters/n1_word_sharing_commit.pt").exists(),
    "local N1 weights",
)
class Sharing(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)
        cls.system = Obj(
            learning=Obj(graph=Growth.load(encoder="n1_sprout")),
            sharing=load("n1_word_sharing_commit", "n1_word_sharing_context"),
        )

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def scene(self):
        c = Obj(system=self.system, turn=4, active_role="cat", _origin=lambda k: 1)
        out = dict(outgoing=True, text="喵，我喜欢小鱼干，脆脆的那种！", ended=True, style="food")
        self.assertIsNone(offered(c, dict(out, ended=False), 5))
        self.assertIsNone(offered(c, dict(out, outgoing=False), 5))
        self.assertIsNone(offered(c, dict(out, corrected=True), 5))
        self.assertIsNone(offered(c, dict(out, style="verbatim"), 5))
        a = offered(c, out, 5)
        c.live_flow = replace(
            Flow.start(5),
            context=Context(day=3, role="cat", turn=4),
            notions=(Notion(4, 5, "cat", "meal", portion=a),),
        )
        return c, a

    def test_gate(self):
        c, a = self.scene()
        self.assertEqual(locate(c, 3, 6, 1)[1][2], "focus")
        self.assertIsNone(locate(c, 3, 6, 2)[0])
        self.assertIsNone(locate(c, 4, 6, 1)[0])
        self.assertIsNone(locate(c, 3, 219, 1)[0])
        c.live_flow = replace(c.live_flow, sends=1)
        self.assertEqual(locate(c, 3, 6, 1)[1][2], "dormant")
        c.active_role = "none"
        self.assertIsNone(locate(c, 3, 6, 1)[0])

    def test_phase_is_not_receipt(self):
        c, a = self.scene()
        b = propose(c, "我也要吃！", 3, 0, 10)
        self.assertEqual(b.sources, (1, 4, 5))
        self.assertIn("小鱼干", b.text)
        self.assertEqual(b.details["phase"], "offered")
        self.assertFalse(b.details["performed"])
        self.assertTrue(b.details["scene_only"])
        c.turn = 5
        c.live_flow = replace(
            c.live_flow,
            context=replace(c.live_flow.context, turn=5),
            notions=(*c.live_flow.notions, Notion(5, 10, "cat", "meal", portion=b.witness)),
        )
        d = propose(c, "呜呜呜为什么不给我吃", 3, 1, 15)
        self.assertEqual(d.sources, (1, 4, 5, 6))
        self.assertEqual(d.details["angle"], "soothe")
        self.assertIn("小鱼干", d.text)
        self.assertEqual(d.witness.phase, "offered")
        self.assertEqual(d.witness.origin, 4)
        self.assertEqual(d.witness.since, 5)
        self.assertIs(d.witness.value, a.value)
        self.assertIsNone(propose(c, "刚才是谁分给谁吃的", 3, 2, 16).witness)
        self.assertEqual(propose(c, "我拿到了", 3, 1, 17).witness.phase, "taken")
        self.assertIsNone(propose(c, "我可以吃巧克力吗", 3, 2, 18))
        self.assertIsNone(propose(c, "我给你顺顺毛", 3, 2, 18))

    def test_ablate_keys_or_values(self):
        s = self.system
        for word in ["麦芽糖", "树莓青柠千层蛋糕", "小米椒芝麻酥脆卷一号"]:
            a = Portion.write(s, word, 4, 10.0, "mentioned", 1)
            self.assertFalse(any(isinstance(x, (tuple, list, bytes)) for x in vars(a).values()))
            self.assertEqual(a.recall(s, 4, 10), word)
            self.assertEqual(a.move(s, "offered").recall(s, 6, 20), word)
            self.assertIsNone(replace(a, phase="given").recall(s, 6, 20))
            self.assertIsNone(replace(a, key=torch.zeros_like(a.key)).recall(s, 4, 10))
            self.assertIsNone(replace(a, value=torch.zeros_like(a.value)).recall(s, 4, 10))
            self.assertLess(a.strength(8, 55), a.strength(4, 10))
            self.assertIsNone(a.recall(s, 13, 10))
            self.assertIsNone(a.recall(s, 4, 220))
            self.assertIsNone(a.recall(s, 3, 10))
        self.assertIsNone(Portion.write(s, "带标点，后半句", 2, 0, "mentioned", 1))

"""State and evidence tests. Actual browser and learned-model results recorded separately."""

from dataclasses import replace
from types import SimpleNamespace as NS
from unittest import TestCase

import torch

from natlife.impulse_session import Context, Flow
from natlife.turn_link import ACTIONS, SCHEMA, WIDTH, Link, batch, vector
from natlife.turn_link_session import channels, observe, propose, sent


def commit(links, turn, kind, value="", role="none", **out):
    actor = NS(turn=turn, active_role=role, witness=tuple(map(ord, value)))
    return observe(
        links, actor, 2, dict(ended=True, operation=dict(intent="link", move=kind), **out), float(turn)
    )


def flow(links, turn=2):
    return replace(Flow.start(1.0), links=links, context=Context(day=2, turn=turn))


class ShortTurn(TestCase):
    def test_projection(self):
        m = Link()
        x = batch(["你在问谁", "我还是想吃点新鲜的"])
        z = vector([tuple(s[0] for s in SCHEMA)] * 2, SCHEMA)
        a, b = m(x, z)
        self.assertEqual(a.shape, (2, len(ACTIONS)))
        self.assertEqual(b.shape, (2, 2, WIDTH))
        self.assertTrue((b[0, :, 4:] < -100).all())
        self.assertTrue(torch.isfinite(a).all())

    def test_sources_by_kind_and_change(self):
        s = commit((), 1, "like", "蓝莓")
        s = commit(s, 2, "slower")
        s = commit(s, 3, "avoid", "青菜")
        s = commit(s, 4, "joy")
        self.assertEqual(len(s), 3)
        labels, ref = channels(flow(s, 4), 2, 4, 5.0, "none")
        self.assertEqual(labels, ("none", "gentle", "avoided", "won"))
        self.assertEqual(ref["avoided"].turn, 3)
        self.assertEqual(ref["gentle"].turn, 2)
        self.assertNotIn("liked", ref)
        s = commit(s, 5, "erase")
        self.assertEqual({t.turn for t in s}, {2, 4})
        self.assertEqual(s, commit(s, 6, "faster", corrected=True))

    def test_no_stale_or_cross_role_read(self):
        f = flow(commit((), 1, "like", "面包"))
        for day, turn, now, role in [
            (3, 2, 2, "none"),
            (2, 3, 2, "none"),
            (2, 2, 303, "none"),
            (2, 2, 3, "cat"),
            (2, 2, 0, "none"),
        ]:
            self.assertFalse(channels(f, day, turn, now, role)[1])
        self.assertFalse(channels(flow(f.links, 7), 2, 7, 8, "none")[1])

    def test_voluntary_requires_actual_delivery(self):
        f = replace(flow(()), sends=1, delivered_tone="concern")
        self.assertEqual(channels(f, 2, 2, 3, "none")[0][0], "none")
        f = replace(f, last_send=(7, 9))
        self.assertEqual(channels(f, 2, 2, 3, "none")[0][0], "concern")
        self.assertEqual(channels(f, 2, 2, 189, "none")[0][0], "none")
        self.assertEqual(sent(dict(text="a", ended=True, corrected=True), "cat"), "none")
        self.assertEqual(sent(dict(text="a", ended=True, style="warm_sad"), "none"), "concern")

    def test_proposal_never_mutates_memory(self):
        f = flow(commit((), 1, "like", "蓝莓"))
        m = NS(read=lambda *args: ("recall", "", 0.995), voice=NS(spell=lambda _: "我听见的是◇。"))
        c = NS(turn=2, active_role="none", live_flow=f, system=NS(turn_link=m))
        q = propose(c, "刚才说的是哪种？", 2, 0, 3)
        self.assertEqual(q.text, "我听见的是蓝莓。")
        self.assertEqual(q.sources, (1, 3))
        self.assertEqual(f, c.live_flow)
        self.assertIsNone(propose(c, "有记得的吗", 3, 0, 5))

"""An idle tick can reconsider an opportunity but cannot invent a game."""

from collections import Counter
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace as Box
from unittest import TestCase, skipUnless

import torch

from natlife.impulse_session import Context, Flow
from natlife.role_follow import CAST, NAME, Follow, Observation, intensity, pick
from natlife.role_follow_session import (
    Echo,
    Scene,
    delivered,
    event,
    express,
    observe,
    plan,
)


class Grounding(TestCase):
    def test_events(self):
        def cue(kind, ctx=Context(), **op):
            return event(dict(style=kind, ended=True, outgoing=True, operation=op), ctx)

        self.assertEqual(cue("cat"), "entry")
        self.assertEqual(cue("word_use", intent="gesture", move="act", contact="toy"), "play")
        self.assertEqual(cue("word_use", intent="gesture", move="decline", contact="toy"), "none")
        self.assertEqual(cue("word_use", intent="sharing", move="ask"), "meal")
        self.assertEqual(cue("word_use", intent="sharing", move="give"), "thanks")
        self.assertEqual(
            cue("conversation", intent="relationship", relation=["agent", "agent", "warm"]), "none"
        )
        self.assertEqual(
            cue("conversation", intent="relationship", relation=["user", "agent", "warm"]), "affection"
        )
        self.assertEqual(cue("warm_sad", Context(mood="sad", refs=(2,))), "sad")
        self.assertEqual(cue("verbatim", Context(mood="sad", refs=(2,))), "none")

    def test_observation_and_abandonment(self):
        c = Box(turn=3, active_role="cat", _origin=lambda _: 3)
        f = Flow.start(1)
        out = dict(outgoing=True, ended=True, text="喵", style="cat")
        s = observe(f, c, Context(day=1), out, 2)
        self.assertEqual(s.cue, "entry")
        f = replace(f, cast=s)
        c.turn = 4

        def read(t=5, day=1, **kw):
            return observe(f, c, Context(day=day), dict(out, **kw), t)

        self.assertEqual(read(style="affinity").previous, "entry")
        self.assertEqual(read(style="affinity", day=2).previous, "none")
        self.assertEqual(read(t=180, style="affinity").previous, "none")
        self.assertEqual(read(ended=False).cue, "stop")
        self.assertIsNone(read(corrected=True))
        c.active_role = "none"
        self.assertIsNone(read())

    def test_delivery_only(self):
        s = Scene(2, 5, "cat", 1, 3, "affection", "none", 0, (), (0.4, 0.4, 0.0), 11)
        op = dict(event="role_follow", origin=5, motive="warmth", flavor=0)
        v = dict(voluntary=True, text="再陪你一会儿", ended=True, operation=op)
        for bad in [
            dict(ended=False),
            dict(corrected=True),
            dict(voluntary=False),
            dict(text=""),
            dict(operation=dict(op, origin=2)),
        ]:
            self.assertIs(delivered(s, dict(v, **bad)), s)
        after = delivered(s, v)
        self.assertEqual(after.recent, (("warmth", 0),))
        self.assertEqual(
            Echo.select(["再陪你一会儿！", "陪你一会儿", "想听故事吗"], after.echoes), "想听故事吗"
        )


@skipUnless(
    (Path(__file__).resolve().parents[1] / "natlife" / "adapters" / (NAME + ".pt")).exists(),
    "local weights",
)
class Learned(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)
        cls.net = Follow.load()
        cls.x = Observation(
            "cat", "affection", "entry", 0.7, 0.6, 0, intensity(36), 36 / 190, 0.80, 0.0, 0.0, 1.0, 1.0
        )

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def test_interventions(self):
        def d(**kw):
            return self.net.decide(replace(self.x, **kw))

        for role in CAST:
            self.assertEqual(d(role=role).motive, "warmth")
            self.assertEqual(d(role=role, cue="entry").motive, "presence")
            self.assertEqual(d(role=role, cue="none", earlier="affection").motive, "quiet")
            self.assertEqual(d(role=role, cue="attention", earlier="play").motive, "play")
            self.assertTrue(d(role=role, cue="attention", earlier="play").linked)
        self.assertEqual(d(cue="contact").motive, "curl")
        self.assertEqual(d(cue="contact", hesitation=0.92).motive, "listen")
        self.assertLess(d(silence=0.0, fade=0.0).readiness, d().readiness)
        for cue in ("meal", "stop", "correction"):
            self.assertEqual(d(cue=cue).motive, "quiet")

    def test_same_scene_independent_seeds(self):
        h = tuple(
            Echo.trace(x)
            for x in (
                "嗨，很高兴和你聊天！",
                "我叫 Galaxy N1。你也可以叫我 N1。",
                "（轻轻跃上窗台）喵？",
                "喜欢呀，喵～（轻轻蹭蹭你的手）",
            )
        )
        d = self.net.decide(self.x)

        def sample(i, recent=()):
            return pick(self.net, self.x, d, i, recent, Echo, h)

        counts = Counter(sample(i)[1] for i in range(128))
        self.assertEqual(set(counts), {-1, 0, 1, 2, 3, 4})
        self.assertLess(max(counts.values()), 48)
        self.assertEqual(sample(10), sample(10))
        self.assertEqual(sample(10, tuple(("warmth", k) for k in range(4)))[1], 4)
        for bad in [dict(permission=0.0), dict(spoke=1.0), dict(fresh=0.0)]:
            self.assertEqual(pick(self.net, replace(self.x, **bad), d, 10, (), Echo, h), ("", -1))

    def test_time_and_scope(self):
        s = Scene(2, 5, "cat", 1, 3, "attention", "play", 4, (5,), (0.4, 0.4, 0.0), 1)
        f = replace(Flow.start(1), context=Context(turn=5, day=2), cast=s)
        c = Box(
            turn=5,
            active_role="cat",
            live_flow=f,
            allow_speech=True,
            floor_action="pass",
            suspended=False,
            delayed=False,
            simulation=False,
            tape=None,
            subject=None,
            occasion_ready=False,
            system=Box(role_follow=self.net),
            _origin=lambda _: 1,
        )
        self.assertIsNone(plan(c, 3, 40))
        self.assertIsNone(plan(c, 2, 183))
        self.assertIsNone(plan(c, 2, 2))
        text, refs, op = plan(c, 2, 40)
        self.assertTrue(text)
        self.assertEqual(refs, [1, 4, 5])
        self.assertEqual(op["motive"], "play")
        self.assertEqual((text, refs, op), plan(c, 2, 40))
        for bad in [
            dict(active_role="knight"),
            dict(turn=6),
            dict(_origin=lambda _: 3),
            dict(allow_speech=False),
            dict(subject="other"),
            dict(live_flow=replace(f, sends=1)),
            dict(floor_action="hold"),
            dict(suspended=True),
        ]:
            out = {}
            self.assertEqual(express(Box(**(vars(c) | bad)), 2, out, 40)[0], "think")
            self.assertFalse(out["text"])

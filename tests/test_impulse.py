"""Control-flow contracts for continuous attention. No local weights needed."""

import unittest
from dataclasses import replace
from datetime import date
from types import SimpleNamespace as NS

import torch

from natlife.attention_stream import Stream
from natlife.impulse import Choice
from natlife.impulse_session import Context, Flow, Offer, compose, draft, step
from natlife.occasion_bank import Cell, Diary, Event
from natlife.resonance_review import accept_review, evidence, neighbors, review

DAY = date(2026, 5, 24)


def fake():
    c = NS(
        turn=3,
        floor_action="pass",
        active_role="none",
        simulation=None,
        delayed=None,
        subject=None,
        occasion_ready=None,
        diary=None,
        tape=None,
        impulse_offer=None,
    )
    f = replace(
        Flow.start(0),
        context=Context(3, DAY.toordinal(), (0.91, 0, 0.6, 0, 0.4), (3,), "sad"),
        choice="concern",
    )
    s = NS(ready=True, epoch=8, flow=f)
    return c, f, s


def cell(kind, i, t, old=()):
    return Cell(kind, torch.eye(10)[i : i + 1], (t,), old)


def row(t, *cells):
    return Event(DAY.toordinal(), DAY.toordinal(), t, cells, 0.7, 0.98)


class TestContinuity(unittest.TestCase):
    def test_legacy_off_does_not_stop_autonomous_lane(self):
        stream = Stream(None, NS(impulse=True), None)
        stream.clear_ideas()
        before = stream.flow
        stream.set_level("off")
        self.assertEqual(stream.level, "low")
        self.assertTrue(stream.ready)
        self.assertIs(before, stream.flow)
        with self.assertRaises(ValueError):
            stream.background_stats()

    def test_control_does_not_zero_state(self):
        _, f, _ = fake()
        data = []

        def record(prev, current, dt):
            data.append((prev, current, dt))
            return Choice(tuple(x + 0.2 for x in prev), "stay", 0.9, 1)

        model = NS(advance=record)
        f = step(model, f, 2, enabled=False)
        g = step(model, f, 9, enabled=False)
        self.assertEqual(g.checks, 2)
        self.assertEqual(data[1][2], 7.0)
        self.assertEqual(data[1][0], f.state)
        self.assertEqual(data[1][1][-3], 0)
        self.assertAlmostEqual(g.state[0], 0.4)

    def test_offer_both_boundaries(self):
        c, f, s = fake()
        offer = Offer(8, f)
        self.assertFalse(offer.attach(c, DAY, s, False))
        self.assertTrue(offer.attach(c, DAY, s, True))
        self.assertIs(c.impulse_offer, offer)
        c.turn += 1
        self.assertEqual(draft(c, DAY, {}, offer), {})
        self.assertIsNone(c.impulse_offer)
        c.turn -= 1
        self.assertFalse(offer.attach(c, date(2026, 5, 25), s, True))
        self.assertFalse(offer.attach(c, DAY, NS(ready=False, epoch=8, flow=f), True))
        self.assertFalse(offer.attach(c, DAY, NS(ready=True, epoch=9, flow=f), True))
        s.flow = replace(f, checks=1)
        self.assertFalse(offer.attach(c, DAY, s, True))
        s.flow = f
        for key, value in (
            ("floor_action", "hold"),
            ("active_role", "cat"),
            ("simulation", object()),
            ("subject", object()),
            ("delayed", True),
            ("occasion_ready", True),
            ("tape", NS(mode="copy")),
            ("diary", NS(pending=True)),
        ):
            with self.subTest(key=key):
                self.assertFalse(offer.attach(NS(**{**vars(c), key: value}), DAY, s, True))
        out = dict(text="unsolicited prior voice")
        self.assertEqual(draft(c, DAY, out, offer), out)

    def test_recalled_pair_rejects_faded_and_unrelated(self):
        cur = row(3, cell("person", 1, 3), cell("food", 2, 3))
        other = row(1, cell("person", 1, 1), cell("food", 3, 1))
        noise = row(2, cell("person", 5, 2), cell("food", 7, 2))
        diary = Diary((other, noise, cur), day=DAY.toordinal(), turn=3)
        bank = NS(retained=lambda rows, *_: [0.7] * len(rows))
        pair = neighbors(bank, diary, cur)
        self.assertEqual(evidence(pair), [1, 3])
        self.assertIs(pair[2], other.get("food"))
        self.assertIs(pair[3], cur.get("food"))
        self.assertFalse(neighbors(bank, diary, noise))
        bank.retained = lambda rows, *_: [0.03] * len(rows)
        self.assertFalse(neighbors(bank, diary, cur))

    def test_only_verified_pair_can_change_speech(self):
        c, f, s = fake()
        a = row(1, cell("person", 1, 1), cell("food", 3, 1))
        b = row(3, cell("person", 1, 3), cell("food", 2, 3))
        c.diary = Diary((a, b), day=DAY.toordinal(), turn=3)
        bank = NS(retained=lambda rows, *_: [0.9] * len(rows), decode=lambda z: str(int(z.key.argmax())))
        c.system = NS(
            occasions=bank,
            link_voice=NS(express=lambda field, a, b, k: a + "+" + b),
            novelty=NS(select=lambda options, history: next(iter(options))),
            impulse_voice=NS(express=lambda *a: "single"),
            resonance=NS(pick=lambda *a: ("bridge", 0.95)),
        )
        ctx = replace(
            f.context,
            topic=b.get("food"),
            signals=(0.0, 0.0, 0.0, 0.95, 0.0),
            row=b,
            adjacent=neighbors(bank, c.diary, b),
        )
        f = replace(f, context=ctx, choice="curiosity")
        self.assertEqual(draft(c, DAY, {}, Offer(8, f))["text"], "single")
        event = review(c.system, f)
        self.assertEqual(event["sources"], [1, 3])
        linked = accept_review(f, event)
        out = draft(c, DAY, {}, Offer(8, linked))
        self.assertEqual(out["text"], "3+2")
        self.assertEqual(out["sources"], [1, 3])
        self.assertIsNone(review(c.system, linked))
        c.diary = Diary((b,), day=DAY.toordinal(), turn=3)
        self.assertEqual(draft(c, DAY, {}, Offer(8, linked))["text"], "single")

    def test_voice_can_decline_all_variants(self):
        _, f, _ = fake()
        voice = NS(impulse_voice=NS(express=lambda *a: "one"), novelty=NS(select=lambda *a: ""))
        f = replace(f, spoken=((0.7, 0.3),))
        self.assertEqual(compose(voice, f, "concern", ""), ("", -1))
        f = replace(f, plan=("concern", -1))
        self.assertEqual(compose(voice, f, "concern", ""), ("", -1))

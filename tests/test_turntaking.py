import unittest
from random import Random

import torch
from torch.nn import functional as F

from natlife.timeline import symbols
from natlife.turntaking import DETAIL_ACTIONS, DETAIL_CUES, Floor
from natlife.turntaking_context import dialogue, stream
from natlife.turntaking_train import stream as original_stream


class FloorTests(unittest.TestCase):
    def test_day_change_cancels_plans_without_erasing_episodic_memory(self):
        from types import SimpleNamespace

        from natlife.initiative_runtime import InitiatedConversation

        episode = object()
        state = SimpleNamespace(
            drive=object(),
            preview=object(),
            suspended=object(),
            delayed=object(),
            story_source=2,
            drive_source=19,
            floor_action="defer",
            floor_cue="hold",
            floor_state=object(),
            book=episode,
        )
        InitiatedConversation.clear_plan(state)
        self.assertIsNone(state.suspended)
        self.assertIsNotNone(state.delayed)
        self.assertEqual(state.floor_action, "defer")
        InitiatedConversation.clear_plan(state, new_day=True)
        self.assertEqual(state.floor_action, "pass")
        self.assertIs(state.book, episode)
        for field in (
            "drive",
            "preview",
            "suspended",
            "delayed",
            "floor_state",
            "story_source",
            "drive_source",
        ):
            self.assertIsNone(getattr(state, field))

    def test_speaker_and_interval_examples_remain_input_only(self):
        from natlife.floor_refine import interval, perspective

        rng = Random(151)
        for sampler in (interval, perspective):
            seen = set()
            for _ in range(2000):
                phrase, label = sampler(rng)
                self.assertIn(label, DETAIL_CUES[:-1])
                self.assertTrue(0 < len(list(symbols(phrase))) <= 94)
                seen.add(label)
            self.assertTrue({"hold", "mute", "release", "ordinary"} <= seen)

    def test_sampling_and_text_budget(self):
        rng = Random(681)
        seen = set()
        for _ in range(4000):
            text, label = dialogue(rng)
            self.assertIn(label, DETAIL_CUES)
            self.assertLessEqual(len(list(symbols(text))), 94)
            seen.add(label)
        self.assertTrue({"mute", "hear", "release", "hold"} <= seen)

    def test_partial_batch_and_stream_are_equivalent(self):
        rng = Random(61)
        for detailed in (False, True):
            floor = Floor(detailed=detailed)
            x, y = stream(rng, 50, DETAIL_CUES, DETAIL_ACTIONS) if detailed else original_stream(rng, 50)
            ids = F.one_hot(torch.tensor([x]), len(floor.cues)).float()
            entire, h = floor(ids)
            a, s = floor(ids[:, :26])
            b, hs = floor(ids[:, 26:], s)
            self.assertTrue(torch.allclose(torch.cat([a, b], 1), entire, atol=0.00001))
            self.assertTrue(torch.allclose(hs, h, atol=0.00001))
            self.assertEqual(entire.size(-1), len(floor.actions))

    def test_only_a_prior_unfinished_utterance_can_resume(self):
        rng = Random(1214)
        observed = set()
        for _ in range(100):
            x, y = stream(rng, 64, DETAIL_CUES, DETAIL_ACTIONS)
            stashed = False
            for cue, action in zip(x, y, strict=True):
                label = DETAIL_CUES[cue]
                decision = DETAIL_ACTIONS[action]
                if decision == "resume":
                    self.assertTrue(stashed)
                    self.assertEqual(label, "release")
                if label in ("release", "interrupt"):
                    stashed = False
                if decision == "defer":
                    stashed = True
                if label in ("hold", "mute"):
                    self.assertEqual(decision, "quiet")
                observed.add(decision)
        self.assertEqual(set(DETAIL_ACTIONS), observed)


if __name__ == "__main__":
    unittest.main()

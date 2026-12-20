"""Check online learning attribution, speculative updates and isolation from dialogue labels."""

import json
import unittest

import torch

from natlife.action_model import Agency
from natlife.action_world import Sensor
from natlife.dialogue_web import Event
from natlife.gauge_memory import Evidence, GaugeMemory, Prediction


class GaugeLearning(unittest.TestCase):
    def setUp(self):
        self.probe = Prediction.begin(Sensor("goal", "fan", resource="ready"))
        self.negative = Evidence("fan", "ready", False, "receipt", 4)

    def test_claims_and_wrong_devices_cannot_train(self):
        for obs in [
            Sensor("claim", "fan", "self", "ran"),
            Sensor("receipt", "fan", value="ran"),
            Sensor("audit", "pump", resource="empty"),
            Sensor("review"),
        ]:
            prediction, label = self.probe.observe(obs, 2)
            self.assertIs(prediction, self.probe)
            self.assertIsNone(label)
        for obs in [
            Sensor("refill", "fan", "self"),
            Sensor("attempt", "fan", "other"),
            Sensor("cancel"),
        ]:
            self.assertEqual(self.probe.observe(obs, 2), (None, None))
        self.assertIsNone(Prediction.begin(Sensor("goal", "lamp")))

    def test_audit_of_pre_attempt_and_post_attempt_have_different_meanings(self):
        audit = Sensor("audit", "fan", "self", "ran", resource="empty")
        self.assertFalse(self.probe.observe(audit, 2)[1].matches)
        step = Sensor("attempt", "fan", "self")
        pending, _ = self.probe.observe(step, 2)
        done, correct = pending.observe(audit, 3)
        self.assertIsNone(done)
        self.assertTrue(correct.matches)
        self.assertEqual(pending.observe(step, 3), (None, None))
        self.assertEqual(
            pending.observe(Sensor("receipt", "fan", value="blocked"), 4), (None, self.negative)
        )

    def test_only_the_observed_resource_feature_changes(self):
        model = Agency()
        mem = GaugeMemory()
        rows = [
            Sensor("goal", "fan", resource="ready"),
            Sensor("goal", "lamp", resource="ready"),
            Sensor("goal", "fan", resource="empty"),
            Sensor("audit", "fan", resource="ready"),
        ]
        ids = torch.tensor([[x.encode() for x in rows]])
        before = model.represent(ids)
        self.assertIs(mem(ids, before), before)
        for _ in range(4):
            mem.update(self.negative)
        after = mem(ids, before)
        self.assertTrue(torch.equal(after[:, 1:], before[:, 1:]))
        self.assertTrue(torch.equal(after[:, :, :-3], before[:, :, :-3]))
        self.assertGreater(float(after[0, 0, -3].detach()), 0.95)
        self.assertTrue(torch.allclose(after[:, :, -3:].sum(-1), torch.ones(1, 4)))
        self.assertEqual(sum(p.numel() for p in mem.parameters()), 1)

    @torch.inference_mode()
    def test_online_parameter_is_branch_local_and_can_be_relearned(self):
        m = GaugeMemory()
        positive = Evidence("fan", "ready", True, "audit", 4)
        self.assertIsNone(m.update(positive))
        self.assertFalse(m.snapshot())
        for _ in range(6):
            value = m.update(self.negative)
            self.assertLess(value["after"], value["before"])
        state = m.snapshot()
        branch = GaugeMemory.restore(json.loads(json.dumps(state)))
        self.assertEqual(branch.snapshot(), state)
        for _ in range(6):
            value = branch.update(positive)
        self.assertGreater(value["after"], 0.8)
        self.assertEqual(m.snapshot(), state)
        self.assertNotEqual(m.snapshot(), branch.snapshot())

    def test_reload_rejects_bad_shapes_and_values(self):
        for state in (
            {"9": [0.1, 2]},
            {"0": [float("nan"), 1]},
            {"1": [8.0, 1]},
            {"2": [0.0, -1]},
            {"-1": [1.0, 3]},
            {"0": [False, True]},
            {"1": [1.0, 2.0, 3.0]},
        ):
            with self.assertRaises(ValueError):
                GaugeMemory.restore(state)
        for data in (
            dict(action="calibrate"),
            dict(action="tick", calibration={}),
            dict(action="calibrate", calibration={"1": ["test", 2]}),
        ):
            with self.assertRaises(ValueError):
                Event(**data)
        actual = Event.model_validate_json('{"action":"calibrate","calibration":{"1":[0.7,2]}}')
        self.assertEqual(GaugeMemory.restore(actual.calibration).counts, {"1": 2})


if __name__ == "__main__":
    unittest.main()

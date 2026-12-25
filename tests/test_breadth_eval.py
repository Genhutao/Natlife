import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import torch
from torch import nn

from natlife import breadth_eval as ev


class Tokenizer:
    def encode(self, text, allow_special=False):
        return list(map(ord, text))

    def encode_multi_turn(self, turns):
        from neural.tokenizer import AI_ID, BOS_ID, EOS_ID, SEP_ID, USER_ID

        p = [BOS_ID]
        for u, a in turns:
            p.extend([USER_ID, *self.encode(u), AI_ID])
            if a is not None:
                p.extend([*self.encode(a), SEP_ID])
        return p + [EOS_ID]


class Causal(nn.Module):
    """Signal X/Y predicts u/v after the shared '=' token; no learned parameters."""

    def __init__(self):
        super().__init__()
        self.anchor = nn.Parameter(torch.zeros(()), requires_grad=False)
        self.config = SimpleNamespace(max_seq_len=2048)
        self.lm_head = nn.Identity()
        self.seen = []

    def forward(self, ids, *, use_live_memory, return_hidden):
        assert not use_live_memory and return_hidden
        self.seen.append(ids[0].tolist())
        h = torch.zeros(*ids.shape, 128)
        for signal, reply in (("X", "u"), ("Y", "v")):
            observed = (ids == ord(signal)).cumsum(dim=1)
            h[:, :, ord(reply)] = 5 * observed * (ids == ord("="))
        return {"hidden": h, "logits": self.lm_head(h)}


def record(*stories):
    lengths = [len(ev.merge(list(ev.pairs(Tokenizer(), s))).tokens) for s in stories]
    r = {"uid": "private-key", "family": "demo", "part": "dev", "dialogues": stories, "lengths": lengths}
    if len(stories) == 2:
        r["change"] = 1
    return r


def fork():
    def history(cue, answer):
        return [
            {"u": "start", "a": "ok"},
            {"u": cue, "a": "same"},
            {"u": "next", "a": "same"},
            {"u": "request", "a": answer},
        ]

    return record(history("X", "=u"), history("YY", "=v!"))


class EvalTest(TestCase):
    def setUp(self):
        self.fw = SimpleNamespace(model=Causal().eval(), tokenizer=Tokenizer())

    def test_single_changed_user_message_and_empty_control(self):
        r = fork()
        prompts, answers, off = ev.fork_inputs(self.fw.tokenizer, r)
        self.assertEqual(off, 1)
        self.assertNotIn(ord("X"), prompts[-1])
        self.assertNotIn(ord("Y"), prompts[-1])
        self.assertEqual(
            prompts[0][: prompts[0].index(ord("X"))] + prompts[0][prompts[0].index(ord("X")) + 1 :],
            prompts[2],
        )
        data = ev.fork_row(self.fw, r)
        self.assertEqual(self.fw.model.seen[::3], [p + [ord("=")] for p in prompts])
        self.assertEqual(data["target_tokens"], [3, 4])
        self.assertEqual([v["first"] for v in data["views"]], [5, -10, 0])
        scores = ev.fork_stats([data])
        self.assertLess(scores["max_prefix_error"], 1e-6)
        for kind in ("first", "full"):
            m = scores["all"][kind]
            self.assertEqual(m["both_correct"], 1)
            self.assertEqual(m["erased_tie"], 1)
            self.assertEqual(m["both_improve_vs_erased"], 1)
            self.assertAlmostEqual(m["mean_nll"]["erased"]["candidate_a"], math.log(128), places=6)
            self.assertEqual(scores["by_distance"]["intervening"][kind], m)
        self.assertEqual(scores["all"]["first"]["mean_history_shift"], 15)
        self.assertAlmostEqual(
            data["views"][0]["full_nll"][0],
            (2 * math.log(128) + math.log(127 + math.exp(5)) - 5) / 3,
            places=6,
        )
        self.assertEqual(answers[0][-1], answers[1][-1])

    def test_eos_can_be_first_difference(self):
        from neural.tokenizer import EOS_ID

        r = fork()
        a, b = r["dialogues"]
        a[-1]["a"] = "ok"
        b[-1]["a"] = "okay"
        r = record(a, b)
        prompts, answers, off = ev.fork_inputs(self.fw.tokenizer, r)
        self.assertEqual(off, 2)
        self.assertEqual(answers[0][off], EOS_ID)
        ev.score_view(self.fw.model, prompts[0], answers, off)
        self.assertEqual(self.fw.model.seen[0], prompts[0] + list(map(ord, "ok")))

    def test_drift_or_leaked_control_rejected(self):
        for key in ("part", "lengths", "diff"):
            r = fork()
            if key == "diff":
                r["dialogues"][1][2]["a"] = "not same"
            elif key == "part":
                r["part"] = "train"
            else:
                r["lengths"][0] += 1
            with self.assertRaises(ValueError):
                ev.fork_row(self.fw, r)
        self.assertFalse(self.fw.model.seen)

    def test_ties_flips_and_style_bias(self):
        stats = ev.compare([(4, 2, 3), (-2, 4, 0), (0, 1, 0), (1, -1, 0), (-3, -3, -3)])
        self.assertEqual(stats["both_correct"], 1)
        self.assertEqual(stats["both_wrong"], 1)
        self.assertEqual(stats["any_tie"], 1)
        self.assertEqual(stats["unchanged_choice"], 2)
        self.assertEqual(stats["positive_shift"], 2)
        self.assertEqual(stats["no_shift"], 1)
        self.assertEqual(stats["both_improve_vs_erased"], 2)
        self.assertEqual(stats["erased_prefers_b"], 1)
        self.assertEqual(stats["a_correct"], 2)
        self.assertEqual(stats["b_correct"], 2)

    def test_long_answer_matches_full_projection_without_truncation(self):
        dialogue = [{"u": "X", "a": "=u"}, {"u": "please", "a": "=u" * 400}]
        r = record(dialogue)
        data = ev.language_row(self.fw, r)
        self.assertEqual(data["lengths"], (3, 801))
        self.assertEqual(len(self.fw.model.seen), 1)
        self.assertEqual(len(self.fw.model.seen[0]), r["lengths"][0])
        self.assertFalse(self.fw.model.lm_head._forward_pre_hooks)
        topic = ev.merge(list(ev.pairs(self.fw.tokenizer, dialogue)))
        logits = self.fw.model(torch.tensor([topic.tokens]), use_live_memory=False, return_hidden=True)[
            "logits"
        ]
        reference = nn.functional.cross_entropy(
            logits[0, list(topic.columns)], torch.tensor(topic.targets), reduction="sum"
        )
        stats = ev.language_stats([data])
        self.assertAlmostEqual(stats["all"]["nll_sum"], float(reference), delta=0.001)
        self.assertEqual(stats["by_length"]["over640"]["targets"], 804)
        self.fw.model.config.max_seq_len = 640
        with self.assertRaises(ValueError):
            ev.language_row(self.fw, r)

    def test_micro_and_macro_loss_are_distinct(self):
        rows = [
            {"family": "a", "positions": 99, "lengths": (1, 3), "nll": (2, 15)},
            {"family": "b", "positions": 55, "lengths": (1,), "nll": (6,)},
        ]
        out = ev.language_stats(rows)["all"]
        self.assertEqual(out["per_token"], 23 / 5)
        self.assertEqual(out["per_answer"], 13 / 3)
        self.assertEqual(out["per_dialogue"], 4.75)

    @torch.inference_mode()
    def test_scratch_attention_matches_independent_prefixes(self):
        # Random tiny architecture only, no checkpoint, no external corpus.
        from neural.config import NeuralBrainConfig
        from neural.model import AdharaNeuralBrain

        config = NeuralBrainConfig(
            vocab_size=264,
            d_model=16,
            n_heads=2,
            n_kv_heads=1,
            n_layers=2,
            local_window_size=8,
            max_seq_len=256,
            memory_dim=8,
            memory_hidden=16,
        )
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(2909)
            model = AdharaNeuralBrain(config).eval()
        self.fw.model = model
        r = fork()
        row = ev.merge(list(ev.pairs(self.fw.tokenizer, r["dialogues"][1])))
        actual = ev.costs(model, row)
        for t, (col, y) in enumerate(zip(row.columns, row.targets, strict=True)):
            p = torch.tensor([row.tokens[: col + 1]])
            expected = -model(p)["logits"][0, -1].log_softmax(0)[y]
            self.assertAlmostEqual(float(actual[t]), float(expected), delta=1e-5)
        stats = ev.fork_stats([ev.fork_row(self.fw, r)])
        self.assertLess(stats["max_prefix_error"], 1e-5)

    def test_isolated_report_and_no_overwrite(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            results = root / "results"
            store = root / "adapters"
            results.mkdir()
            store.mkdir()
            (store / "tiny.pt").write_bytes(b"adapter")
            (root / "tokenizer.json").write_bytes(b"tokenizer")
            training = {
                "base": "base",
                "modules": 1,
                "sha256": ev.digest(store / "tiny.pt"),
                "curriculum": {"sha256": "set"},
            }
            (results / "train_tiny.json").write_text(json.dumps(training), encoding="utf8")
            for p in (
                "breadth_eval.py",
                "fork_archive.py",
                "joint_scenes.py",
                "scene_batch.py",
                "distill.py",
                "adhara_lora.py",
            ):
                (root / p).write_bytes(b"demo")
            records = [{"part": "train"}, fork(), record([{"u": "secret", "a": "ok"}])]
            report = {
                "prior": "earlier",
                "sha256": "set",
                "stats": {"folds": {"dev": {"pairs": 1, "dialogues": 3}}},
            }
            self.fw.digest_before = "base"
            self.fw.state_digest = lambda: "same"
            self.fw.soul_dir = root
            with (
                patch.object(ev, "ROOT", root),
                patch.object(ev, "STORE", store),
                patch.object(ev, "load", return_value=(records, report)),
                patch.object(ev, "AdharaClient", return_value=SimpleNamespace(fw=self.fw)) as client,
                patch.object(ev, "fold_for_inference", return_value=1),
            ):
                ev.run("tiny", "test")
                for attempt in ("existing_report", "only_details"):
                    public = results / "breadth_eval_test.json"
                    if attempt == "existing_report":
                        raw = public.read_text("utf8")
                        self.assertNotIn("private-key", raw)
                        self.assertNotIn("secret", raw)
                        self.assertEqual(json.loads(raw)["language"]["all"]["answers"], 1)
                    else:
                        public.unlink()
                    with self.assertRaises(FileExistsError):
                        ev.run("tiny", "test")
                client.assert_called_once()

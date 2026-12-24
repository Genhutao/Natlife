"""Render time references with verifiable evidence slots. No text history."""

from collections import Counter

import torch

from .moment import TIMES
from .neural_dialogue import restore
from .role_goal_plan import VARIANTS, Speller

NAME = "n1_moment_voice_path"
TEMPLATES = {
    "formula": "A",
    "value": "A",
    "held": "A",
    "failed": "A",
    "unknown": "",
    "uncertain": "",
    "kind": "",
    "hurt": "",
    "change": "AB",
    "both": "AB",
    "waiting": "AB",
    "wait_first": "AB",
    "neither": "AB",
    "again": "A",
    "paired": "",
    "uplift": "",
    "down": "",
    "stable_kind": "",
    "stable_hurt": "",
    "return_kind": "",
    "return_hurt": "",
    "vary_kind": "",
    "vary_hurt": "",
}
SPEAKERS = ("none", "cat", "knight", "villain")
SCHEMA = (TIMES[1:], tuple(TEMPLATES), SPEAKERS, VARIANTS)


class MomentVoice(Speller):
    @classmethod
    def load(cls, name=NAME):
        ck = restore(name)
        if ck["schema"] != SCHEMA:
            raise ValueError("temporal speech schema")
        model = cls(SCHEMA, *ck["dictionary"])
        model.load_state_dict(ck["model"])
        return model.eval()

    @torch.inference_mode()
    def say(self, when, act, role, variant, *args):
        if when not in TIMES[1:] or act not in TEMPLATES:
            return
        if len(args) != len(TEMPLATES[act]):
            return
        speaker = role if role in SPEAKERS else "none"
        line = self.spell((when, act, speaker, VARIANTS[variant % len(VARIANTS)]))
        if not line or Counter(c for c in line if c in "AB") != Counter(TEMPLATES[act]):
            return
        for slot, v in zip(TEMPLATES[act], args, strict=True):
            line = line.replace(slot, v)
        return line

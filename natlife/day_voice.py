"""Ground an N1 acknowledgement in a single observed fast-weight update."""

import hashlib
import json
from pathlib import Path

import torch

from .role_goal_plan import Speller

ROOT = Path(__file__).resolve().parent
FIELDS = ("preference", "meal", "choice", "where", "heard")
MOVES = ("first", "again", "correct", "retract")
TONES = ("plain", "warm", "light")
SCHEMA = (FIELDS, (False, True), MOVES, TONES, (0, 1, 2))
SLOTS = ("\ue100", "\ue101", "\ue102")
STEPS = 36


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def render(text, parts):
    person, obj, value = parts
    keys = (person not in ("", "我"), bool(obj), True)
    if not text or not value or any(text.count(k) != n for k, n in zip(SLOTS, keys, strict=True)):
        return None
    if any(k in p for p in parts for k in SLOTS):
        return None
    return text.translate(str.maketrans(dict(zip(SLOTS, parts, strict=True))))


class Resonance:
    def __init__(self, net, available):
        self.net = net.eval().requires_grad_(False)
        self.available = available

    @classmethod
    def load(cls, tag):
        if not tag.isalnum():
            raise ValueError("invalid voice")
        p = ROOT / "adapters" / f"day_voice_{tag}.pt"
        report = json.loads((ROOT / "results" / f"day_voice_{tag}.json").read_text("utf8"))
        if report["sha256"] != digest(p):
            raise ValueError("incompatible expression weights")
        ck = torch.load(p, map_location="cpu", weights_only=True)
        if ck["schema"] != SCHEMA:
            raise ValueError("voice factor mismatch")
        net = Speller(SCHEMA, STEPS, ck["vocabulary"])
        net.load_state_dict(ck["state"], strict=True)
        return cls(net, ck["coverage"])

    @torch.inference_mode()
    def express(self, field, parts, mode, repeated, mood, variant):
        person, obj, value = parts
        if field not in FIELDS or bool(person) != (field != "heard") or bool(obj) != (field == "where"):
            return None
        if not all(not part or part.isalnum() for part in parts):
            return None
        move = {"event": "again" if repeated else "first", "replace": "correct", "withdraw": "retract"}[
            mode
        ]
        voice = (
            "warm"
            if mood in ("sad", "anxious", "angry", "lonely")
            else "light"
            if mood in ("happy", "relieved")
            else "plain"
        )
        base = (field, person not in ("我", ""), move)
        for tone in dict.fromkeys((voice, "plain", "warm")):
            prefix = (*base, tone)
            count = self.available.get(prefix, 0)
            if count:
                surface = self.net.spell((*prefix, variant % count))
                if mode == "withdraw":
                    return surface if surface and not any(k in surface for k in SLOTS) else None
                return render(surface, parts)
        return None

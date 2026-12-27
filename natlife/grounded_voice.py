"""Short conditional clauses for already accepted actions and evidence.

The decoder cannot read transcripts. It receives a typed speech act, a
persona, a current mood and a variation code. Copy operations refer only to
live operands. Its output never decides who owns a prop, who has actually
acted, whether the model should speak, or which recollection is true.
"""

from collections import Counter

import torch
from torch import nn

from .dialogue_state import MOODS
from .neural_dialogue import restore

NAME = "n1_grounded_voice"
ROLES = ("none", "cat", "knight", "villain")
KINDS = ("enter", "prop", "plain", "event", "habit", "verified", "reported", "source", "unknown")
SLOTS = dict(enter="", prop="X", plain="", event="CV", habit="CV", verified="XV",
             reported="XV", source="XS", unknown="V")
SAMPLES = 8
SCHEMA = ("situated-clauses-1", ROLES, MOODS, KINDS, SLOTS, SAMPLES)


class Voice(nn.Module):
    def __init__(self, alphabet, width):
        super().__init__()
        self.alphabet = alphabet
        self.width = width
        self.features = nn.ModuleList(
            nn.Embedding(n, 48) for n in (len(KINDS), len(ROLES), len(MOODS), SAMPLES)
        )
        self.initial = nn.Sequential(nn.Linear(192, 144), nn.SiLU(), nn.Linear(144, 112), nn.Tanh())
        self.symbols = nn.Embedding(len(alphabet) + 1, 64)
        self.context = nn.Linear(112, 32, bias=False)
        self.cell = nn.GRU(96, 112, batch_first=True)
        self.emit = nn.Linear(112, len(alphabet))

    def condition(self, controls):
        return self.initial(torch.cat([e(controls[:, i]) for i, e in enumerate(self.features)], -1))

    def forward(self, controls, prior):
        control = self.condition(controls)
        # Give late copy decisions the same information as the first token.
        context = self.context(control).unsqueeze(1).expand(-1, prior.size(1), -1)
        x = torch.cat((self.symbols(prior), context), -1)
        return self.emit(self.cell(x, control.unsqueeze(0))[0])

    @torch.inference_mode()
    def generate(self, controls):
        control = self.condition(controls)
        context = self.context(control).unsqueeze(1)
        h = control.unsqueeze(0)
        start = controls.new_full((len(controls), 1), len(self.alphabet))
        output = []
        done = torch.zeros(len(controls), dtype=torch.bool, device=controls.device)
        token = start
        for _ in range(self.width):
            x, h = self.cell(torch.cat((self.symbols(token), context), -1), h)
            token = self.emit(x).argmax(-1)
            output.append(token)
            done = done | token[:, 0].eq(0)
            if done.all():
                break
        return ["".join(self.alphabet[k] for k in row).partition("\0")[0] if 0 in row else ""
                for row in torch.cat(output, 1).tolist()]

    @classmethod
    def load(cls, name):
        saved = restore(name)
        if saved["schema"] != SCHEMA:
            raise ValueError("invalid situated voice")
        model = cls(saved["alphabet"], saved["width"])
        model.load_state_dict(saved["model"])
        return model.eval()

    def speak(self, kind, variant, *, role="none", mood="neutral", **bound):
        if kind not in KINDS or role not in ROLES or mood not in MOODS:
            return ""
        if (kind in ("plain", "prop", "enter")) != (role != "none"):
            return ""
        # Evidence does not depend on the actor's affect. A mood may affect
        # the opening but cannot change which field or witness is copied.
        if kind != "enter":
            mood = "neutral"
        if any(not isinstance(bound.get(c), str) or not bound[c] for c in SLOTS[kind]):
            return ""
        ctrl = [KINDS.index(kind), ROLES.index(role), MOODS.index(mood), variant % SAMPLES]
        program = self.generate(torch.tensor([ctrl]))[0]
        if not program or Counter(c for c in program if c in "CXVS") != Counter(SLOTS[kind]):
            return ""
        return "".join(bound.get(k, k) if k in "CXVS" else k for k in program)


def opening(c, text, out, seed):
    """Render an accepted role entry. The current stage is never a receipt."""
    actor = getattr(c.system, "role_entry", None)
    voice = getattr(c.system, "grounded_voice", None)
    role = out.get("role")
    if not voice or role not in ROLES[1:] or not hasattr(actor, "focus_frame"):
        return
    from .role_focus_frame import delivered

    if not delivered(c, out) or out.get("style") != role or out.get("resumed"):
        return
    frame = actor.focus_frame(text)
    prop = ""
    if (
        frame and frame.kind == role and frame.confidence >= 0.9
        and frame.direction == "actor" and frame.direction_score >= 0.9
        and frame.action and 0 < len(frame.object) <= 14 and frame.object.isalnum()
    ):
        prop = frame.object
    mood = out.get("mood", "neutral")
    prefix = voice.speak("enter", seed, role=role, mood=mood)
    tail = voice.speak("prop" if prop else "plain", seed // SAMPLES, role=role, X=prop)
    if prefix and tail:
        out["text"] = prefix + tail
        out["stage"].update(grounded=True, prop=bool(prop), mood=mood)
        c.opening_count = getattr(c, "opening_count", 0) + 1

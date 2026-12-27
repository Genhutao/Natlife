"""Learned operand selection for acted scenes. No training text is imported here."""

from copy import deepcopy

import torch
from torch import nn

from .neural_dialogue import restore
from .role_description import FORMAT, RoleDescription
from .role_entry import MAX_TURN, Entry
from .verbatim import encode

BASE = "n1_role_description_g"
ADAPTER = "n1_role_focus"
SLOTS = ("role", "object", "place", "peer", "alias")
INTENTS = ("inherit", "stage", "block", "request")
TYPES = ("cast", "cat", "knight", "villain")
SCHEMA_V1 = (FORMAT, SLOTS, INTENTS, TYPES, 1)
SCHEMA = (FORMAT, SLOTS, INTENTS, TYPES, 2)


class FocusReader(nn.Module):
    """Learn per-character arguments plus a decision to defer to the prior reader.

    The type classifier sees only context-free embeddings at the actor addresses.
    In particular, a familiar persona in a place or object cannot vote on type.
    """

    def __init__(self, parent):
        super().__init__()
        self.register_buffer("index", parent.index.clone(), persistent=False)
        for name in ("embedding", "norm", "offset", "local", "attend"):
            setattr(self, name, deepcopy(getattr(parent, name)))
        self.pool = deepcopy(parent.classify[:-1])
        self.intent = nn.Linear(128, len(INTENTS))
        self.tags = nn.Linear(64, len(SLOTS) + 1)
        self.persona = nn.Sequential(nn.Linear(128, 64), nn.SiLU(), nn.Linear(64, len(TYPES)))

    def encode(self, ids):
        valid = ids.ne(0).unsqueeze(-1)
        positions = valid.float().cumsum(1)
        count = valid.sum(1, keepdim=True).clamp_min(1)
        coords = torch.cat(
            (positions / count, 1 - positions / count, positions.eq(1), positions.eq(count)), -1
        )
        letters = self.norm(self.embedding(self.index[ids]))
        x = (letters + self.offset(coords)) * valid
        for block in self.local:
            x = block(x, valid)
        return x, valid, letters

    def summarize(self, x, valid):
        attention = self.attend(x).masked_fill(~valid, -1e4).transpose(1, 2).softmax(-1)
        return self.pool((attention @ x).flatten(1))

    def forward(self, ids):
        x, valid, letters = self.encode(ids)
        return self.intent(self.summarize(x, valid)), self.tags(x), letters

    def classify_actor(self, letters, mask):
        selected = mask.unsqueeze(-1)
        mean = (letters * selected).sum(1) / selected.sum(1).clamp_min(1)
        peak = letters.masked_fill(~selected, -1e4).amax(1)
        peak = torch.where(selected.any(1), peak, torch.zeros_like(peak))
        return self.persona(torch.cat((mean, peak), -1))


class AddressReader(FocusReader):
    """Joint copy pointers and dense tags. Each operand can also point to null."""

    def __init__(self, parent):
        super().__init__(parent)
        self.recurrent = nn.LSTM(64, 32, batch_first=True, bidirectional=True)
        self.scale = nn.LayerNorm(64)
        self.projection = nn.Linear(64, 64)
        self.bounds = nn.Linear(64, 2 * len(SLOTS))
        self.empty = nn.Linear(128, 2 * len(SLOTS))

    def forward(self, ids):
        x, valid, letters = self.encode(ids)
        contextual, _ = self.recurrent(self.scale(x) * valid)
        x = (x + self.projection(contextual)) * valid
        pooled = self.summarize(x, valid)
        spans = torch.cat([self.empty(pooled).unsqueeze(1), self.bounds(x).masked_fill(~valid, -1e4)], 1)
        return self.intent(pooled), self.tags(x), letters, spans


def addresses(text, spans, tags, *, with_offsets=False):
    """Decode a contiguous non-overlapping argument with optional null evidence.

    Both endpoints vote for presence. The tag head supplies evidence inside
    the span, so the endpoints alone cannot bridge a contradictory clause.
    """
    n = len(text)
    bounds = spans.transpose(0, 1).reshape(len(SLOTS), 2, n + 1)
    gain = bounds[:, 0, 1:, None] + bounds[:, 1, None, 1:]
    gain -= bounds[:, :, 0].sum(1)[:, None, None]
    mass = tags.softmax(-1)[:, 1:].transpose(0, 1) - 0.5
    total = nn.functional.pad(mass.cumsum(1), (1, 0))
    gain += 1.5 * (total[:, None, 1:] - total[:, :-1, None])
    gain = gain.masked_fill(torch.ones(n, n, dtype=torch.bool).tril(-1), -1e4)
    scores, best = gain.flatten(1).max(-1)
    fields, used, actor = {}, set(), torch.zeros(1, n, dtype=torch.bool)
    offsets = {}
    for index in scores.argsort(descending=True).tolist():
        if scores[index] <= 0:
            continue
        start, end = divmod(int(best[index]), n)
        if not used.isdisjoint(range(start, end + 1)):
            continue
        used.update(range(start, end + 1))
        fields[SLOTS[index]] = text[start : end + 1]
        offsets[SLOTS[index]] = (start, end + 1)
        if index == 0:
            actor[:, start : end + 1] = True
    return (fields, actor, offsets) if with_offsets else (fields, actor)


def operands(text, tags):
    """Require a single contiguous source for every copied operand."""
    picks = tags.argmax(-1).tolist()
    spans = {}
    for i, name in enumerate(SLOTS, 1):
        offsets = [j for j, label in enumerate(picks) if i == label]
        if offsets and offsets[-1] - offsets[0] + 1 == len(offsets):
            spans[name] = text[offsets[0] : offsets[-1] + 1]
    return spans


class RoleFocus(RoleDescription):
    """Use the original voice, state transitions and learned non-scene intents."""

    def __init__(self, vocabulary, dictionary, speech, reader=AddressReader):
        super().__init__(vocabulary, dictionary, speech)
        self.focus = reader(self)
        self.frame = None
        self.measure = None
        self.address = None
        self.scope = None

    @classmethod
    def load(cls, name=ADAPTER):
        data = restore(name)
        if data["schema"] not in (SCHEMA, SCHEMA_V1):
            raise ValueError("incompatible role focus checkpoint")
        reader = AddressReader if data["schema"] == SCHEMA else FocusReader
        model = cls(data["vocabulary"], data["dictionary"], data["speech"], reader)
        if data.get("frame_schema"):
            from .role_focus_frame import FRAME_SCHEMA, FrameHeads

            if data["frame_schema"] != FRAME_SCHEMA:
                raise ValueError("incompatible scene operand checkpoint")
            model.frame = FrameHeads()
        if data.get("amount_schema"):
            from .role_focus_amount import AMOUNT_SCHEMA, Measure

            if data["amount_schema"] != AMOUNT_SCHEMA:
                raise ValueError("incompatible portion reader")
            model.measure = Measure()
        if data.get("scene_schema"):
            from .role_focus_scene import SCENE_SCHEMA, SceneReader

            if data["scene_schema"] != SCENE_SCHEMA:
                raise ValueError("incompatible scene query checkpoint")
            model.address = SceneReader()
        if data.get("scope_schema"):
            from .role_focus_scene import SCOPE_SCHEMA, ScopeReader

            if data["scope_schema"] != SCOPE_SCHEMA:
                raise ValueError("incompatible scene scope checkpoint")
            model.scope = ScopeReader()
        model.load_state_dict(data["model"])
        return model.eval()

    @torch.inference_mode()
    def focus_frame(self, text):
        if self.frame is None or not text or not 0 < len(text.strip()) <= MAX_TURN:
            return
        text = text.strip()
        logits, tags, letters, spans = self.focus(encode([text]))
        prob, idx = logits.softmax(-1)[0].max(-1)
        if INTENTS[int(idx)] != "stage" or float(prob) < 0.9:
            return
        fields, actor, offsets = addresses(text, spans[0], tags[0], with_offsets=True)
        if "role" not in fields or "object" not in fields:
            return
        strength, who = self.focus.classify_actor(letters, actor).softmax(-1)[0].max(-1)
        kind = TYPES[int(who)]
        if "alias" in fields or "peer" in fields or float(strength) < 0.8:
            kind = "cast"
        return self.frame.read(text, kind, float(prob), fields, offsets)

    def seed_sharing(self, c, text, day, out, now, prior):
        if self.frame is None:
            return prior
        from .role_focus_frame import seed

        if self.address is not None:
            from .role_focus_scene import accept

            c.scene_focus = accept(self, c, text, day, out, now)
        return seed(self, c, text, day, out, now, prior)

    def propose_scene(self, c, text, day, variant, now):
        if self.address is not None:
            from .role_focus_scene import propose

            return propose(self, c, text, day, variant, now)

    def scene_portion(self, c, out, now):
        if self.frame is not None:
            from .role_focus_frame import scene_portion

            return scene_portion(c, out, now)

    def continued_request(self, c, text, day, variant, now, rows):
        if self.frame is not None:
            from .role_focus_frame import continue_scene

            return continue_scene(self, c, text, day, variant, now, rows)

    @torch.inference_mode()
    def inspect(self, text):
        text = text.strip()
        if not 1 <= len(text) <= MAX_TURN:
            return "inherit", 0.0, {}, "cast", 0.0
        logits, tags, letters, *extra = self.focus(encode([text]))
        prob, idx = logits.softmax(-1)[0].max(-1)
        if extra:
            fields, actor = addresses(text, extra[0][0], tags[0])
        else:
            fields = operands(text, tags[0])
            actor = tags.argmax(-1).eq(1)
        types = self.focus.classify_actor(letters, actor)
        strength, who = types.softmax(-1)[0].max(-1)
        return INTENTS[int(idx)], float(prob), fields, TYPES[int(who)], float(strength)

    @torch.inference_mode()
    def parse(self, text, prior=None):
        kind, score, fields, persona, certainty = self.inspect(text)
        if kind == "stage" and score >= 0.9:
            if "role" not in fields:
                return Entry("block", score), {}
            # The named and two-party scene state can keep addresses for both
            # players. A single built-in persona has no such fields.
            if "peer" in fields or "alias" in fields or certainty < 0.8:
                persona = "cast"
            return Entry(persona, score), fields
        if kind == "block" and score >= 0.94:
            return Entry("block", score), {}
        entry, old = super().parse(text, prior)
        if kind == "request" and score >= 0.94 and entry.kind not in ("act", "join", "company"):
            # Leave the request to the action interpreter, suppressing a
            # speculative name or role write in the older binding network.
            return Entry("block", score), {}
        return entry, old

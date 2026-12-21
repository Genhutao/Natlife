"""Learn a performance cue, focus span and voice without a run-time character sheet."""

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from .dialogue_state import MAX_NAME, MOODS, ROLES, TurnEncoder
from .dialogue_voice import VARIANTS, DialogueVoice
from .timeline import batch_text, decode, segment_indices

DIRECTIONS = ("plain", "enter_cat", "enter_knight", "enter_villain", "enter_named", "exit", "stay")


class SceneEncoder(TurnEncoder):
    def __init__(self, scenes):
        super().__init__()
        self.scenes = tuple(scenes)
        self.kinds = (*DIRECTIONS, *scenes)
        self.label[-1] = nn.Linear(self.label[-1].in_features, len(self.kinds))
        # The causal N1 stack provides local features. A backward tag pass isolates
        # the end of an unfamiliar name before the next verb or punctuation.
        d = self.config.d_model
        self.name = nn.Sequential(nn.Linear(d * 2, d), nn.SiLU(), nn.Linear(d, 1))

    def forward(self, ids, lengths):
        from .model import NatlifeModel

        b, t = ids.shape
        pos = torch.arange(t, device=ids.device)[None].expand(b, t)
        mask = pos >= lengths[:, None]
        back = (lengths[:, None] - pos - 1).clamp_min(0)
        inverse = ids.gather(1, back).masked_fill(mask, 0)
        out = NatlifeModel.forward(self, torch.cat([ids, inverse]), project_logits=False)
        f, r = out["hidden"].chunk(2, 0)
        r = r.gather(1, back[:, :, None].expand(b, t, self.config.d_model))
        att = self.pool(f).masked_fill(mask[:, :, None], -100.0).transpose(1, 2).softmax(-1)
        bag = (self.tok_emb(ids) * (~mask)[:, :, None].to(f.dtype)).sum(1) / lengths.to(f.dtype).sqrt()[
            :, None
        ]
        logits = self.label(torch.cat(((att @ f).flatten(1), bag * 8), dim=1))
        span = self.name(torch.cat([f, r], -1)).squeeze(-1).masked_fill(ids < 8, -100.0)
        return logits, span, out["aux_loss"]


@dataclass(frozen=True)
class Interpretation:
    cue: str
    entity: torch.Tensor
    confidence: float


@dataclass
class Theatre:
    sensor: SceneEncoder
    actor: DialogueVoice
    needs_word: tuple[bool, ...]
    styles: tuple[str, ...]
    memory: object = None
    perspective: object = None
    narrative: object = None

    @classmethod
    def load(cls, name="n1_stage"):
        from .neural_dialogue import restore

        perspective = None
        recipient=name=="n1_recipient"
        shared = recipient or name == "n1_shared"
        if name in ("n1_viewpoint", "n1_nuance", "n1_discourse", "n1_shared","n1_recipient"):
            from .viewpoint import PointOfView

            perspective = PointOfView.load("n1_discourse" if shared else name)
            name = "n1_recipient" if recipient else "n1_props"
        s = restore(name)
        a = restore("n1_actor")
        if s["scenes"] != a["scenes"] or a["roles"] != ROLES or s["directions"] != DIRECTIONS:
            raise ValueError("incompatible role models")
        extra = s.get("extra", ())
        reader = SceneEncoder((*s["scenes"], *extra))
        reader.load_state_dict(s["model"])
        voice = DialogueVoice(a["alphabet"], a["width"], styles=a["scenes"])
        voice.load_state_dict(a["model"])
        memory = None
        if extra:
            from .cast_memory import CastMemory

            memory = CastMemory.load(reader.kinds, "n1_shared_memory" if shared else name + "_memory")
        narrative = None
        if shared:
            from .narrative import Narrative

            narrative = Narrative.load(reader.kinds)
        return cls(
            reader.eval(),
            voice.eval(),
            a["needs_word"] + tuple(cue.startswith("alias_") for cue in extra),
            a["scenes"],
            memory,
            perspective,
            narrative,
        )

    @torch.inference_mode()
    def perceive(self, text):
        ids, lengths = batch_text([text])
        logits, scores, _ = self.sensor(ids, lengths)
        p, idx = logits.softmax(-1).max(1)
        cue = self.sensor.kinds[int(idx)]
        span = F.pad(ids, (0, 1)).gather(1, segment_indices(scores, MAX_NAME))
        needs = cue == "enter_named" or (
            cue in self.sensor.scenes and self.needs_word[self.sensor.scenes.index(cue)]
        )
        if needs:
            try:
                word = decode([i for i in span[0].tolist() if i >= 8])
            except ValueError:
                word = ""
            if not word or word not in text:
                cue = "plain"
        else:
            span = torch.zeros_like(span)
        return Interpretation(cue, span, float(p))

    def project(self, scene, role):
        direction = scene.cue
        if scene.confidence >= 0.75:
            if direction.startswith("enter_"):
                return (
                    direction.removeprefix("enter_"),
                    None,
                    scene.entity if direction == "enter_named" else None,
                )
            if role != "none":
                if direction in ("exit", "stay"):
                    return ("role_exit" if direction == "exit" else "role_keep"), None, None
                if direction == "identity" and role == "named":
                    return "identity", None, None
                if direction in self.sensor.scenes and direction not in ("comfort", "interrupt"):
                    return "role_talk", scene, None
        return None, None, None

    @torch.inference_mode()
    def speak(self, reading, role, variant):
        def one(i, n):
            return F.one_hot(torch.tensor([i]), n).float()

        if self.narrative is not None and (
            reading.cue == "story" or role == "none" and reading.cue in self.narrative.labels
        ):
            return self.narrative.realize(reading.cue, reading.entity, role, variant)
        scenes = self.styles
        cue = "your_name" if reading.cue.startswith("alias_") else reading.cue
        return self.actor.generate(
            one(scenes.index(cue), len(scenes)),
            one(ROLES.index(role), len(ROLES)),
            torch.zeros(1, len(MOODS)),
            one(variant, VARIANTS),
            reading.entity,
            limit=60,
        )[0]

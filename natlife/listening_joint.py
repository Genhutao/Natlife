"""Use the same utterance features to classify a clue and propose a speaking cue.

No natural-language triggers. The existing recurrent floor is the only
component which can turn a proposed cue into a speaking permission.
"""

from __future__ import annotations

import torch
from torch import nn

from .listening import CUES, SCHEMA, Link, ListenEncoder, Listener
from .listening_voice import ListeningVoice
from .neural_dialogue import restore
from .quantity_net import code

LABELS = ("inherit", "hold", "ordinary", "release")
JOINT = ("listening-2", SCHEMA, LABELS)


class SharedEncoder(ListenEncoder):
    def __init__(self):
        super().__init__()
        self.meaning = nn.Linear(self.meaning.in_features, len(CUES) + len(LABELS))

    @classmethod
    def extend(cls, parent):
        model = cls()
        state = model.state_dict()
        for k, v in parent.state_dict().items():
            dst = state[k]
            if k.startswith("meaning."):
                dst = dst[: len(CUES)]
            dst.copy_(v)
        return model

    def joint(self, ids, numeric):
        result, pos = super().forward(ids, numeric)
        return result[:, : len(CUES)], pos, result[:, len(CUES) :]

    def forward(self, ids, numeric):
        score, pos, _ = self.joint(ids, numeric)
        return score, pos

    @torch.inference_mode()
    def suggest(self, c, text):
        if not text or len(text) > 94 or c.active_role != "none":
            return None
        _, _, score = self.joint(*code([text]))
        quality, k = score[0].softmax(0).max(0)
        if not int(k) or float(quality) < 0.92:
            return None
        cue = LABELS[int(k)]
        # Outside a pending episode retain the original voice specialist's
        # rich distinctions between interruptions, invitations and silence.
        if cue != "hold" and c.floor_action not in ("quiet", "defer", "listen"):
            return None
        floor = c._floor_model()
        x = floor.choose.weight.new_zeros(1, 1, len(floor.cues))
        x[0, 0, floor.cues.index(cue)] = 1.0
        y, h = floor(x, c.floor_state)
        return cue, floor.actions[int(y.argmax())], h


def load(tag):
    ck = restore(tag)
    if ck["schema"] == SCHEMA:
        return Listener.load(tag, ListeningVoice.load())
    if ck["schema"] != JOINT:
        raise ValueError("invalid listener variant")
    reader = SharedEncoder()
    reader.load_state_dict(ck["reader"])
    link = Link()
    link.load_state_dict(ck["link"])
    return Listener(reader.eval(), link.eval(), ListeningVoice.load())

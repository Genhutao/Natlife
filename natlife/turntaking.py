"""A learned floor controller shared by direct replies, follow-ups and idle actions."""

import torch
from torch import nn
from torch.nn import functional as F

from .initiative_model import EXTRA, Openness
from .timeline import batch_text

CUES = ("ordinary", "mute", "hold", "release", "ack", "limit", "interrupt", "idle")
ACTIONS = ("pass", "quiet", "single")
DETAIL_CUES = (*CUES[:-1], "hear", "idle")
DETAIL_ACTIONS = (*ACTIONS, "listen", "resume", "defer")
D = 32


class Floor(nn.Module):
    """N1 perceptual encoder with small recurrent state that also advances in silence."""

    def __init__(self, detailed=False):
        super().__init__()
        self.encoder = Openness()
        self.coupled = False
        self.cues, self.actions = (DETAIL_CUES, DETAIL_ACTIONS) if detailed else (CUES, ACTIONS)
        if detailed:
            self.encoder.label[-1] = nn.Linear(self.encoder.label[-1].in_features, len(self.cues) - 1)
        self.gru = nn.GRU(len(self.cues), D, batch_first=True)
        self.choose = nn.Linear(D, len(self.actions))

    def forward(self, probabilities, state=None):
        if probabilities.device.type == "privateuseone":
            g = self.gru
            h = probabilities.new_zeros((len(probabilities), D)) if state is None else state[0]
            hs = []
            for x in F.linear(probabilities, g.weight_ih_l0, g.bias_ih_l0).unbind(1):
                ir, iz, inn = x.chunk(3, -1)
                hr, hz, hn = F.linear(h, g.weight_hh_l0, g.bias_hh_l0).chunk(3, -1)
                z = (iz + hz).sigmoid()
                new = (inn + (ir + hr).sigmoid() * hn).tanh()
                h = new + z * (h - new)
                hs.append(h)
            out, state = torch.stack(hs, dim=1), h[None]
        else:
            out, state = self.gru(probabilities, state)
        return self.choose(out), state

    @torch.no_grad()
    def couple(self):
        """Add a zero-initialized residual over the invitation reader's logits."""
        if self.coupled or self.cues != DETAIL_CUES:
            raise ValueError("need an uncoupled detailed reader")
        prior = self.encoder.label[-1]
        n = prior.out_features
        layer = nn.Linear(
            prior.in_features, n + len(EXTRA), device=prior.weight.device, dtype=prior.weight.dtype
        )
        layer.weight.zero_()
        layer.bias.zero_()
        layer.weight[:n].copy_(prior.weight)
        layer.bias[:n].copy_(prior.bias)
        self.encoder.label[-1] = layer
        self.coupled = True

    def readouts(self, texts):
        scores = self.encoder(*batch_text(texts, next(self.parameters()).device))[0]
        n = len(self.cues) - 1
        return scores[:, :n], scores[:, n:]

    def distribution(self, texts):
        return self.readouts(texts)[0].softmax(-1)

    @torch.inference_mode()
    def sense(self, text, state):
        if text is None:
            x = self.choose.weight.new_zeros(1, len(self.cues))
            x[:, -1] = 1
        else:
            x = F.pad(self.distribution([text]), (0, 1))
        logits, new = self(x[:, None, :], state)
        return self.cues[int(x.argmax())], self.actions[int(logits.argmax())], new


def load_floor(name="n1_floor"):
    from .neural_dialogue import restore

    weights = restore(name)
    m = Floor(detailed=weights["cues"] == DETAIL_CUES)
    if weights["cues"] != m.cues or weights["actions"] != m.actions:
        raise ValueError("incompatible floor controls")
    if "invitation" in weights:
        if weights["invitation"] != EXTRA:
            raise ValueError("incompatible invitation controls")
        m.couple()
    m.load_state_dict(weights["model"])
    return m.eval()

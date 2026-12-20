"""N1 fusion of two sparse dialogue encoders and learned incident evidence.

Lexical projections contain training statistics only. The mixing, event
scoring and abstention heads receive no strings or source indices.
"""

import torch
from torch import nn
from torch.nn import functional as F

from .dialogue_state import N, TurnEncoder


class Calibration(nn.Module):
    def __init__(self, events, hidden=48):
        super().__init__()
        self.events = events
        self.register_buffer("tone", torch.zeros(N, events - 1))
        self.mix = nn.Sequential(nn.Linear(2 * N + 5, hidden), nn.SiLU(), nn.Linear(hidden, 1))
        self.residual = nn.Sequential(
            nn.Linear(2 * N + 5, hidden), nn.SiLU(), nn.Dropout(0.20), nn.Linear(hidden, N)
        )
        self.support = nn.Sequential(
            nn.Linear(11, 24), nn.SiLU(), nn.Linear(24, 12), nn.SiLU(), nn.Linear(12, 1)
        )

    def forward(self, prior, current, raw, lexical, lengths):
        a = prior.softmax(1)
        b = current.softmax(1)
        unit_count = lengths[:, None].float()
        inputs = torch.cat(
            [
                a,
                b,
                a.amax(1, keepdim=True),
                b.amax(1, keepdim=True),
                unit_count / 36,
                lexical[:, :, 0].amax(1, keepdim=True),
                lexical[:, :, 1].amax(1, keepdim=True),
            ],
            1,
        )
        mix = self.mix(inputs).sigmoid()
        combined = mix * current + (1 - mix) * prior + self.residual(inputs)
        certainty = combined.softmax(1)
        local = certainty @ self.tone
        tone_agreement = b @ self.tone
        prior_agreement = a @ self.tone
        incident = raw.softmax(1)
        event = incident[:, 1:]
        mass = incident[:, 0:1].expand_as(event)
        yes = lexical[:, :, 0]
        strength = yes.amax(1, keepdim=True).expand_as(yes)
        rows = torch.cat(
            (
                lexical,
                torch.stack(
                    [
                        event,
                        mass,
                        local,
                        prior_agreement,
                        tone_agreement,
                        strength,
                        unit_count.expand_as(event) / 36,
                    ],
                    2,
                ),
            ),
            2,
        )
        selection = self.support(rows)[:, :, 0]
        return combined, torch.cat([torch.zeros_like(selection[:, :1]), selection], 1), mix


class Coherence(nn.Module):
    def __init__(self, events):
        super().__init__()
        self.general = TurnEncoder()
        self.personal = TurnEncoder(events=events)
        self.events = events
        self.calibration = Calibration(events)
        self.register_buffer("evidence", torch.zeros(self.general.config.vocab_size, (events - 1) * 2))
        self.register_buffer("phrase", torch.zeros(16384, events - 1))

    @property
    def pool(self):
        return self.general.pool

    @property
    def config(self):
        return self.general.config

    @property
    def attn_config(self):
        return self.general.attn_config

    def observe(self, ids, lengths):
        first, names, key = self.general.sense(ids, lengths, features=True)
        second, _, _, raw = self.personal.sense(ids, lengths, features=True, return_event=True)
        token, frequency = F.embedding(ids, self.evidence).chunk(2, 2)
        hashed = (ids[:, :-1] * 131 + ids[:, 1:]) % self.phrase.size(0)
        pair = F.embedding(hashed, self.phrase)
        # Never score padding or a BOS / EOS boundary as a learned phrase, even after a hash collision.
        pair = pair * ((ids[:, :-1] >= 8) & (ids[:, 1:] >= 8))[:, :, None].to(pair.dtype)
        stats = torch.stack((token.sum(1) / 4, frequency.sum(1) / 4, pair.sum(1) / 3, token.amax(1)), 2)
        return (first, second, raw, stats, lengths), names, key

    def sense(self, ids, lengths, *, features=False, return_event=False):
        state, names, key = self.observe(ids, lengths)
        logits, event, _ = self.calibration(*state)
        extra = (event,) if return_event else ()
        if features:
            return logits, names, key, *extra
        return logits.softmax(-1), names, *extra

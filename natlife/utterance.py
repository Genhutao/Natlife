"""Autoregressive Chinese output from neural memory reads. No answer catalogue at inference."""

import torch
from torch import nn
from torch.nn import functional as F

from .concept_train import pack, tokenizer
from .continual import digest

# The N1 model import above registers the Adhara2 source tree.
from neural.config import BOS_ID, EOS_ID  # isort: skip


class Utterance(nn.Module):
    def __init__(self, d=64, hidden=128):
        super().__init__()
        self.start = nn.Sequential(nn.Linear(3 * d, hidden), nn.Tanh())
        self.gru = nn.GRU(d + hidden, hidden, batch_first=True)
        self.query = nn.Linear(hidden, d)
        self.gates = nn.Linear(hidden, 7)
        self.precision = nn.Parameter(torch.zeros(()))
        self.sharpness = nn.Parameter(torch.tensor(3.6))
        self.bias = nn.Parameter(torch.zeros(32768))

    def unrolled(self, x, state):
        # The fused GRU kernel is unavailable on DirectML. Use the same weights and gate order.
        g = self.gru
        h = state[0]
        steps = []
        for item in x.unbind(1):
            ir, iz, inn = F.linear(item, g.weight_ih_l0, g.bias_ih_l0).chunk(3, dim=-1)
            hr, hz, hn = F.linear(h, g.weight_hh_l0, g.bias_hh_l0).chunk(3, dim=-1)
            reset = (ir + hr).sigmoid()
            z = (iz + hz).sigmoid()
            n = (inn + reset * hn).tanh()
            h = n + z * (h - n)
            steps.append(h)
        return torch.stack(steps, 1), h.unsqueeze(0)

    def features(self, out, emb):
        latent = F.normalize((out["logits"] * 3).softmax(-1) @ F.normalize(emb, dim=-1), dim=-1)
        h = F.normalize(out["query_state"], dim=-1)
        traces = F.normalize(out["traces"], dim=-1)
        # Subword ambiguity varies independently at each end of an evidence link.
        candidates = traces[:, [1, 4]]
        certainty = F.linear(candidates, F.normalize(emb, dim=-1)).amax(-1)
        reliability = (certainty[:, 0] - certainty[:, 1]).view(-1, 1, 1).expand(-1, 1, latent.shape[-1])
        return torch.cat([latent.unsqueeze(1), traces, h.unsqueeze(1), reliability], dim=1)

    def forward(self, features, previous, vocab, state=None, candidates=None):
        d = features.size(-1)
        cond = self.start(features[:, [0, 1, 6]].flatten(1) * d**0.5)
        x = torch.cat((previous * d**0.5, cond[:, None].expand(-1, previous.size(1), -1)), dim=-1)
        state = cond.unsqueeze(0) if state is None else state
        if x.device.type == "privateuseone":
            z, state = self.unrolled(x, state)
        else:
            z, state = self.gru(x, state)
        # Copy attention can select a retrieved entity or the generated token embedding.
        energies = self.gates(z)
        delta = self.precision * features[:, 7:8, :1]
        weights = torch.cat(
            [
                energies[:, :, :3],
                energies[:, :, 3:4] + delta,
                energies[:, :, 4:6],
                energies[:, :, 6:] - delta,
            ],
            dim=-1,
        ).softmax(-1)
        projected = F.normalize(self.query(z), dim=-1)
        y = weights[:, :, :1] * projected + weights[:, :, 1:] @ features[:, :6]
        logits = F.linear(F.normalize(y, dim=-1), vocab) * self.sharpness.exp().clamp(max=100)
        return logits + (self.bias if candidates is None else self.bias[candidates]), state

    @torch.no_grad()
    def generate(self, out, emb, limit=48):
        features = self.features(out, emb)
        vocab = F.normalize(emb, dim=-1)
        prev = torch.full((len(features), 1), BOS_ID, device=features.device, dtype=torch.long)
        done = torch.zeros_like(prev, dtype=torch.bool)
        state = None
        rows = []
        for _ in range(limit):
            scores, state = self(features, vocab[prev], vocab, state)
            prev = scores.argmax(-1)
            done |= prev == EOS_ID
            rows.append(prev.masked_fill(done, EOS_ID))
            if done.all():
                break
        result = torch.cat(rows, 1).tolist()
        return [
            dict(text=tokenizer().decode(r[: r.index(EOS_ID)] if EOS_ID in r else r), ended=EOS_ID in r)
            for r in result
        ]


def load_decoder(path, base):
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    if digest(base) != ckpt["parent_sha256"]:
        raise ValueError("decoder requires its original N1 weights")
    decoder = Utterance()
    decoder.load_state_dict(ckpt["model"])
    return decoder.eval()


@torch.no_grad()
def speak(decoder, session, question, ablate=""):
    if session.state is None:
        raise ValueError("record at least one turn")
    out = session.model(*pack([question]), memory=session.state, ablate=ablate)
    return decoder.generate(out, session.model.tok_emb.weight)[0]

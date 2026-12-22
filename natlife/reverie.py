"""Short, explicitly fictional compositions and bounded recall of a displayed one.

No text from the conversation, evidence graph or personal profile is used to
compose imagery. This model takes only a coarse mood index, local sampling
state and the openings of its own recent pieces. It cannot emit chat or
write a memory by itself.
"""

import secrets
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from .dialogue_state import MOODS

STAGES = 4
ARCH = "reverie-2"
CHARS = 4096
LIMIT = 48
MIN_CONFIDENCE = 0.92


def encode(lines):
    result = torch.zeros(len(lines), LIMIT, dtype=torch.long)
    for i, s in enumerate(lines):
        codes = [1 + ord(c) % CHARS for c in s[:LIMIT]]
        result[i, : len(codes)] = torch.tensor(codes, dtype=torch.long)
    return result


class Reverie(nn.Module):
    """Predict the next phrase from earlier ones. A separate read head
    discriminates a question about a spontaneous idea from opinion, factual
    recall, role-play, speculation about the user or a text operation."""

    def __init__(self, lexicon):
        super().__init__()
        self.lexicon = lexicon
        n = 1 + sum(len(part) for part in lexicon)
        self.embed = nn.Embedding(n, 40)
        self.mood = nn.Embedding(len(MOODS), 64)
        self.cell = nn.GRU(40, 64, batch_first=True)
        self.output = nn.Linear(64, n)
        self.letters = nn.Embedding(CHARS + 1, 24, padding_idx=0)
        self.windows = nn.ModuleList(nn.Conv1d(24, 32, k) for k in (2, 3, 5))
        self.read = nn.Sequential(
            nn.Linear(32 * 3 + 24, 48), nn.SiLU(), nn.Dropout(0.15), nn.Linear(48, 2)
        )

    def unroll(self, words, state):
        # DirectML has no fused GRU cell. Execute the same reset, update and
        # new gates with the original trained matrices on the selected device.
        gates = F.linear(words, self.cell.weight_ih_l0, self.cell.bias_ih_l0)
        outputs = []
        for t in range(words.size(1)):
            xr, xz, xn = gates[:, t].chunk(3, -1)
            hr, hz, hn = F.linear(state, self.cell.weight_hh_l0, self.cell.bias_hh_l0).chunk(3, -1)
            r = (xr + hr).sigmoid()
            z = (xz + hz).sigmoid()
            n = (xn + r * hn).tanh()
            state = n + z * (state - n)
            outputs.append(state)
        return torch.stack(outputs, 1)

    def compose(self, ids, affect):
        words, state = self.embed(ids), self.mood(affect)
        if ids.device.type == "privateuseone":
            h = self.unroll(words, state)
        else:
            h, _ = self.cell(words, state[None])
        return self.output(h)

    def request(self, ids):
        z = self.letters(ids).transpose(1, 2)
        features = [conv(z).amax(-1) for conv in self.windows]
        features.append(z.sum(2) / ids.ne(0).float().sum(-1, keepdim=True).clamp_min(1))
        return self.read(torch.cat(features, -1))

    def forward(self, ids, mood, requests):
        return self.compose(ids, mood), self.request(requests)

    @classmethod
    def load(cls, name="n1_reverie_trace"):
        from .neural_dialogue import restore

        bundle = restore(name)
        if bundle["arch"] != (ARCH, MOODS) or len(bundle["lexicon"]) != STAGES:
            raise ValueError("wrong imagery checkpoint")
        net = cls(bundle["lexicon"])
        net.load_state_dict(bundle["model"])
        return net.eval()

    @torch.inference_mode()
    def make(self, mood, recent=(), *, seed=None):
        # The generator belongs to this sample. Another tab or the training
        # worker cannot perturb it by changing a global torch seed.
        rng = torch.Generator().manual_seed(secrets.randbits(63) if seed is None else seed)
        style = torch.tensor([MOODS.index(mood) if mood in MOODS else 0])
        prefix = [0]
        words = []
        offset = 1
        for vocab in self.lexicon:
            logits = self.compose(torch.tensor([prefix]), style)[
                0, -1, offset : offset + len(vocab)
            ].clone()
            if not words:
                for phrase in recent:
                    for j, token in enumerate(vocab):
                        if phrase.startswith(token):
                            logits[j] -= 4.5
            local = int(torch.multinomial(logits.softmax(-1), 1, generator=rng))
            words.append(vocab[local])
            prefix.append(offset + local)
            offset += len(vocab)
        return "".join(words)

    @torch.inference_mode()
    def answer(self, text, sketch):
        if len(text) > LIMIT:
            return None
        prob, creative = self.request(encode([text])).sigmoid()[0].tolist()
        if prob < MIN_CONFIDENCE:
            return None
        latest, imagery = sketch
        return IdeaRead(imagery if creative > 0.5 else latest, prob, creative > 0.5)


@dataclass(frozen=True)
class Published:
    """A small, expiring public receipt. Never part of a saved profile."""

    turn: int
    day: int
    when: float
    summary: str
    sources: tuple
    fiction: bool

    def visible(self, turn, day, now):
        return self.day == day and 0 <= turn - self.turn < 2 and 0 <= now - self.when <= 120


@dataclass(frozen=True)
class IdeaRead:
    item: Published | None
    confidence: float
    creative: bool

    @property
    def sources(self):
        return () if self.item is None or self.item.fiction else self.item.sources

    @property
    def text(self):
        if self.item:
            return (
                "刚才我想象了这样一幕。" if self.item.fiction else "刚才在回顾我们聊过的事。"
            ) + self.item.summary
        if self.creative:
            return "这里没有刚才那段自由联想的记录。"
        return "本页暂时没有可以复述的近期思考摘要。"

    def report(self):
        return dict(
            confidence=round(self.confidence, 5),
            fiction=bool(self.item and self.item.fiction),
            available=bool(self.item),
            creative=self.creative,
        )

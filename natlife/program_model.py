"""Generate lexical Python tokens from a Chinese instruction using the N1 sparse encoder."""

import re
from dataclasses import asdict

import torch
from torch import nn
from torch.nn import functional as F

from .model import NatlifeConfig, NatlifeModel
from .timeline import batch_text

CONFIG = NatlifeConfig(
    vocab_size=22024,
    d_model=80,
    n_heads=4,
    n_kv_heads=2,
    n_layers=2,
    max_seq_len=384,
    local_window_size=64,
    top_k=2,
    initial_experts=4,
    expert_hidden=120,
    shared_hidden=80,
)
PAD, BOS, EOS, UNK = range(4)
LEX = re.compile(
    r"\n *| *[A-Za-z_]\w*| *\d+| *(?:==|!=|<=|>=|//|<<|>>|\*\*|\+=|-=|\*=|:=|->)| *[^ \n]| +"
)


def lex(source):
    tokens = LEX.findall(source)
    if "".join(tokens) != source:
        raise ValueError("lexical round trip")
    return tokens


def vocabulary(programs):
    return ["<pad>", "<start>", "<end>", "<unknown>"] + sorted({t for p in programs for t in lex(p)})


class ProgramN1(NatlifeModel):
    def __init__(self, words, config=CONFIG, hidden=192):
        super().__init__(config)
        self.words = list(words)
        self.state_adapter.requires_grad_(False)
        self.pool = nn.Linear(config.d_model, 4)
        self.condition = nn.Sequential(
            nn.Linear(4 * config.d_model, hidden), nn.SiLU(), nn.LayerNorm(hidden)
        )
        self.lexemes = nn.Embedding(len(words), 96, padding_idx=PAD)
        self.writer = nn.LSTM(96 + hidden, hidden, num_layers=2, batch_first=True)
        self.project = nn.Sequential(nn.LayerNorm(hidden), nn.Linear(hidden, len(words)))

    def encode(self, ids, lengths):
        if ids.size(1) > self.config.max_seq_len:
            raise ValueError("instruction too long")
        info = super().forward(ids, project_logits=False)
        context = info["hidden"]
        positions = torch.arange(ids.size(1), device=ids.device)
        valid = positions[None, :] < lengths[:, None]
        attention = self.pool(context).masked_fill(~valid[:, :, None], -100).transpose(1, 2).softmax(-1)
        code = self.condition((attention @ context).flatten(1))
        return code, info["aux_loss"]

    def write_tokens(self, code, prev, state=None):
        seq = torch.cat([self.lexemes(prev), code[:, None, :].expand(-1, prev.size(1), -1)], dim=-1)
        hidden, state = self.writer(seq, state)
        return self.project(hidden), state

    def loss(self, ids, lengths, outputs, supervision=None):
        code, aux = self.encode(ids, lengths)
        previous = outputs[:, :-1]
        alignment = code.new_zeros(())
        if supervision is not None:
            head, labels = supervision
            # Class identities are discarded with the training objective. All output
            # tokens are still learned and decoded autoregressively.
            alignment = F.cross_entropy(head(code), labels)
            mask = (previous >= 4) & (torch.rand_like(previous, dtype=torch.float) < 0.14)
            previous = previous.masked_fill(mask, UNK)
        logits, _ = self.write_tokens(F.dropout(code, 0.08, self.training), previous)
        target = outputs[:, 1:]
        ce = F.cross_entropy(logits.transpose(1, 2), target, ignore_index=PAD)
        with torch.no_grad():
            exact = ((logits.argmax(-1) == target) | (target == PAD)).all(1).sum()
        return ce + aux * 0.003 + 0.35 * alignment, exact

    @torch.inference_mode()
    def generate(self, questions, limit=384):
        if not questions or limit < 1:
            raise ValueError("empty batch or limit")
        code, _ = self.encode(*batch_text(questions, self.tok_emb.weight.device))
        next_id = torch.full((len(questions), 1), BOS, device=self.tok_emb.weight.device)
        state = None
        outputs = [[] for _ in questions]
        done = set()
        for _ in range(limit):
            logits, state = self.write_tokens(code, next_id, state)
            next_id = logits.argmax(-1)
            for i, (value,) in enumerate(next_id.tolist()):
                if i in done:
                    continue
                if value == EOS:
                    done.add(i)
                else:
                    outputs[i].append(self.words[value])
            if len(done) == len(questions):
                break
        return [("".join(out), i in done) for i, out in enumerate(outputs)]

    def checkpoint(self):
        return dict(
            model=self.state_dict(),
            words=self.words,
            config=asdict(self.config),
            hidden=self.writer.hidden_size,
        )


def load_program(path):
    state = torch.load(path, map_location="cpu", weights_only=True)
    m = ProgramN1(state["words"], NatlifeConfig(**state["config"]), state["hidden"])
    m.load_state_dict(state["model"])
    return m.eval()

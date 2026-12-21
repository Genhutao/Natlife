"""Train an inverse reading of emitted code, conditioned on the N1 question representation.

Search scores model-generated token sequences only. Neither training programs, an AST,
test vectors nor an interpreter are available to the inference method.
"""

import torch
from torch import nn
from torch.nn import functional as F

from .program_model import BOS, EOS, PAD
from .timeline import batch_text


class ReverseReader(nn.Module):
    def __init__(self, vocab, hidden=192, d=64):
        super().__init__()
        self.embed = nn.Embedding(vocab, d, padding_idx=PAD)
        self.windows = nn.ModuleList(nn.Conv1d(d, d, 3, dilation=k, padding=k) for k in (1, 2, 4, 8))
        self.norm = nn.ModuleList(nn.LayerNorm(d) for k in self.windows)
        self.read = nn.Linear(d, 4)
        self.damage = nn.Linear(d, 1)
        self.verdict = nn.Sequential(nn.Linear(4 * d, 2 * d), nn.SiLU(), nn.Linear(2 * d, 9))
        self.inverse = nn.Sequential(
            nn.LayerNorm(4 * d), nn.Linear(4 * d, 2 * d), nn.SiLU(), nn.Linear(2 * d, d)
        )
        self.forward_read = nn.Sequential(
            nn.LayerNorm(4 * hidden), nn.Linear(4 * hidden, 2 * d), nn.SiLU(), nn.Linear(2 * d, d)
        )
        self.scale = nn.Parameter(torch.tensor(2.3))

    def forward(self, code, context):
        mask = code.eq(PAD)
        x = self.embed(code)
        for conv, norm in zip(self.windows, self.norm, strict=True):
            h = norm(x).masked_fill(mask[:, :, None], 0)
            x = x + F.silu(conv(h.transpose(1, 2)).transpose(1, 2))
        fields = self.read(x).masked_fill(mask[:, :, None], -1e4).transpose(1, 2).softmax(-1)
        whole = (fields @ x).flatten(1)
        verdict = self.verdict(whole)
        backwards = F.normalize(self.inverse(whole))
        forwards = F.normalize(self.forward_read(context))
        agree = forwards @ backwards.T * self.scale.exp().clamp_max(30.0)
        return verdict[:, 0], verdict[:, 1:], self.damage(x).squeeze(-1), agree


def summary(memory):
    z, _, _, _, sections = memory
    return torch.cat((z, sections.flatten(1)), 1)


def rank(scores, complete, length, credible, agree, arity_predicted, arity_read):
    # A shared scale over all tasks. No reward for agreement with known solutions.
    n, w = scores.shape
    a = arity_predicted.softmax(-1)
    b = arity_read.reshape(n, w, -1).softmax(-1)
    agreement = (a[:, None] * b).sum(-1)
    return (
        scores / length.float().clamp_min(1).pow(0.6)
        + 0.47 * F.logsigmoid(credible.reshape_as(scores))
        + 0.32 * agreement.clamp_min(1e-6).log()
        + 0.16 * agree
        - 0.8 * (~complete).float()
    )


@torch.inference_mode()
def propose(model, reader, texts, width=16, limit=384):
    """Each prefix extends autoregressively, without grammar constraints or external test feedback."""
    if not texts or not 0 < width < len(model.words) or limit < 1:
        raise ValueError("invalid search request")
    device = model.tok_emb.weight.device
    n = len(texts)
    memory, _, plan = model.read_parts(*batch_text(texts, device))
    context = summary(memory)
    memory = tuple(x.repeat_interleave(width, 0) for x in memory)
    previous = torch.full((n * width, 1), BOS, dtype=torch.long, device=device)
    out = previous.view(n, width, 1)
    logp = torch.full((n, width), -torch.inf, device=device)
    logp[:, 0] = 0.0
    done = torch.zeros_like(logp, dtype=torch.bool)
    state = None
    batch = torch.arange(n, device=device)
    for _ in range(limit):
        logits, h = model.write_tokens(memory, previous, state)
        choice = logits[:, 0].log_softmax(-1).reshape(n, width, -1)
        choice.masked_fill_(done[:, :, None], -torch.inf)
        choice[:, :, PAD].masked_fill_(done, 0.0)
        logp, which = (choice + logp[:, :, None]).flatten(1).topk(width, -1)
        origin = which // choice.size(-1)
        token = which % choice.size(-1)
        location = (origin + width * batch[:, None]).flatten()
        state = tuple(t.index_select(1, location) for t in h)
        out = torch.cat((out.gather(1, origin[:, :, None].expand_as(out)), token[:, :, None]), -1)
        done = done.gather(1, origin) | token.eq(EOS)
        previous = token.reshape(-1, 1)
        if done.all():
            break
    credible, num, _, all_match = reader(out.flatten(0, 1), context)
    match = all_match.view(n, n, width)[batch, batch]
    value = rank(logp, done, out.ne(PAD).sum(2), credible, match, plan[:, :8], num)
    selected = out[batch, value.argmax(-1)]
    result = []
    for seq in selected.tolist():
        end = EOS in seq
        ids = seq[1 : seq.index(EOS) if end else len(seq)]
        result.append(("".join(model.words[i] for i in ids), end))
    return result


class Duplex(nn.Module):
    """A writer and an independent, question-conditioned inverse reader."""

    def __init__(self, writer, reader, width=16):
        super().__init__()
        self.writer = writer
        self.reader = reader
        self.width = width

    def generate(self, questions, limit=384):
        if not questions:
            raise ValueError("empty input")
        return [
            row
            for i in range(0, len(questions), 4)
            for row in propose(
                self.writer, self.reader, questions[i : i + 4], width=self.width, limit=limit
            )
        ]

    @classmethod
    def restore(cls, checkpoint):
        from .model import NatlifeConfig
        from .variety_program import LinkedProgram

        words = checkpoint["words"]
        writer = LinkedProgram(words, NatlifeConfig(**checkpoint["config"]), checkpoint["hidden"])
        reader = ReverseReader(len(words), writer.writer.hidden_size)
        writer.load_state_dict(checkpoint["model"])
        reader.load_state_dict(checkpoint["reader"])
        return cls(writer.eval(), reader.eval(), checkpoint["width"]).eval()

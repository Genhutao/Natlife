"""Calibrate a token router between two encoders of the same decoder.

The router sees uncertainty, agreement, input coverage and role consistency.
It cannot see task labels, names, vocabulary identities, or demonstrations.
Only internal structural calibration programs are used for fitting. Each
training question is seen with and without independently renamed variables.
"""

import json
import time
from random import Random

import torch
from torch import nn
from torch.nn import functional as F

from .concept_train import ROOT
from .continual import digest
from .induction_codec import pack, pad
from .induction_probe import rename
from .induction_rank import checkpoint, interface, read_writer
from .induction_transfer import read_transfer
from .program_model import PAD


def describe(a, b):
    p = a.exp()
    iseq = (a.argmax(-1) == b.argmax(-1)).float()
    overlap = torch.minimum(p, b.exp()).sum(-1)

    def values(x, y):
        top, idx = x.topk(2, dim=-1)
        keep = top[..., 0]
        alternative = y.gather(-1, idx[..., :1]).squeeze(-1)
        return [keep, top[..., 0] - top[..., 1], alternative, (-x * x.exp()).sum(-1)]

    return torch.stack([iseq, overlap, *values(a, b), *values(b, a)], -1)


def context(mem_a, mem_b, coverage, counts, roles):
    result = [coverage, F.cosine_similarity(mem_a[0], mem_b[0])]
    for mem in (mem_a, mem_b):
        score = mem[-2].softmax(-1)
        compat = (score * counts.softmax(-1)).sum(-1)
        tension = (mem[-1].sigmoid() - roles.sigmoid()).square().mean(-1)
        result.extend([score.amax(-1), compat, tension])
    return torch.stack(result, -1)


def combine(a, b, gate):
    return torch.logaddexp(a + F.logsigmoid(gate), b + F.logsigmoid(-gate))


class Router(nn.Module):
    def __init__(self, d=18):
        super().__init__()
        self.register_buffer("base", torch.zeros(d))
        self.register_buffer("scale", torch.ones(d))
        self.decide = nn.Sequential(nn.Linear(d, 20), nn.SiLU(), nn.Linear(20, 1))

    def forward(self, x):
        return self.decide(((x - self.base) / self.scale).clamp(-5.0, 5.0))


class Mixture:
    def __init__(self, teacher, original, reader, canonical, pointer, router):
        self.teacher = teacher
        self.old = original
        self.reader = reader
        self.new = canonical
        self.pointer = pointer
        self.router = router
        if original.words != canonical.words:
            raise ValueError("decoder alphabet changed")
        self.words = original.words

    def read(self, questions):
        teacher = [self.old.question(t) for t in questions]
        fraction = []
        for spans in teacher:
            terms = [g for row in spans for g in row]
            fraction.append(terms.count(1) / max(1, len(terms)))
        one = self.teacher.read(*pack(teacher))
        two = self.reader.read(*pack([self.new.question(t) for t in questions]))
        counts, roles, names = self.pointer.infer(questions)
        x = context(one, two, torch.tensor(fraction), counts, roles)
        return (*one, *two, x), names

    def pair(self, memory, tokens, state=None):
        left, right = (None, None) if state is None else (state[:2], state[2:])
        a, sa = self.teacher.write_tokens(memory[:7], tokens, left)
        b, sb = self.reader.write_tokens(memory[7:14], tokens, right)
        a, b = a.log_softmax(-1), b.log_softmax(-1)
        meta = memory[-1][:, None, :].expand(-1, tokens.size(1), -1)
        x = torch.cat((describe(a, b), meta), -1)
        return x, a, b, (*sa, *sb)

    def write_tokens(self, memory, tokens, state=None):
        x, a, b, new = self.pair(memory, tokens, state)
        return combine(a, b, self.router(x)), new

    @torch.inference_mode()
    def best(self, texts, limit=240):
        memory, _ = self.read(texts)
        previous = torch.ones(len(texts), 1, dtype=torch.long)
        done = torch.zeros(len(texts), dtype=torch.bool)
        out = []
        state = None
        for _ in range(limit):
            scores, state = self.write_tokens(memory, previous, state)
            scores[:, :, [0, 1, 3]] = -1e4
            previous = scores[:, -1].argmax(-1, keepdim=True)
            previous[done] = 0
            out.append(previous[:, 0])
            done = done | previous[:, 0].eq(2)
            if done.all():
                break
        return torch.stack(out, dim=1)


@torch.no_grad()
def examples(stream, rows):
    rng = Random(14997)
    jobs = []
    for i, row in enumerate(rows):
        for q in rng.sample(row.statements, min(2, len(row.statements))):
            alt = rename(q, row.source, i + 17355)
            code = stream.old.program(row.form)
            jobs.extend([(q, code), (alt, code)])
    rng.shuffle(jobs)
    blocks = []
    for j in range(0, len(jobs), 12):
        texts, ids = zip(*jobs[j : j + 12], strict=True)
        truth = pad(ids)
        memory, _ = stream.read(texts)
        x, a, b, _ = stream.pair(memory, truth[:, :-1])
        target = truth[:, 1:]
        mask = target.ne(PAD) & target.ne(3)

        def own(v):
            return v.gather(-1, target.unsqueeze(-1))[mask]

        blocks.append((x[mask], own(a), own(b)))
    return tuple(torch.cat(v) for v in zip(*blocks, strict=True))


@torch.no_grad()
def review(router, data):
    x, a, b = data
    raw = router(x)
    return dict(
        tokens=len(x),
        teacher=float(-a.mean()),
        transfer=float(-b.mean()),
        equal=float(-combine(a, b, torch.zeros_like(raw)).mean()),
        routed=float(-combine(a, b, raw).mean()),
        mean_teacher_weight=float(raw.sigmoid().mean()),
    )


def fit(router, data, steps=330):
    x, a, b = data
    router.base.copy_(x.mean(0))
    router.scale.copy_(x.std(0).clamp_min(1e-4))
    optimizer = torch.optim.AdamW(router.parameters(), lr=0.012, weight_decay=0.03)
    for _ in range(steps):
        ix = torch.randint(len(x), (1024,))
        raw = router(x[ix])
        loss = -combine(a[ix], b[ix], raw).mean() + 0.0003 * raw.square().mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(router.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
    return router.eval()


def make():
    writer, one, t = read_writer("writer")
    reader, two, r = read_transfer()
    pointer, i = interface(t)
    if t["training"] != r["training"]:
        raise ValueError("different training streams")
    meta = dict(
        teacher=t["sha256"],
        reader=r["sha256"],
        pointer=i["sha256"],
        training=t["training"],
        source={
            s: digest(ROOT / s)
            for s in (
                "induction_mixture.py",
                "induction_probe.py",
                "induction_transfer.py",
                "induction_rank.py",
            )
        },
    )
    return Mixture(writer, one, reader, two, pointer, Router()), meta


def load():
    stream, meta = make()
    state, info = checkpoint("mixture")
    if any(info[k] != v for k, v in meta.items()):
        raise ValueError("mixture changed")
    stream.router.load_state_dict(state)
    stream.router.eval()
    return stream, info


def train():
    from .induction_train import corpus
    from .program_provenance import fingerprint

    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.manual_seed(186211)
    clock = time.monotonic()
    stream, info = make()
    source, held = corpus()
    if info["training"] != fingerprint(
        json.dumps([(p.source, p.statements) for p in source], ensure_ascii=False)
    ):
        raise ValueError("untrusted split")
    calib = [p for p in held if int(p.label, 16) // 10 % 4]
    verify = [p for p in held if not int(p.label, 16) // 10 % 4]
    if {p.label for p in calib} & {p.label for p in verify}:
        raise ValueError("internal validation leak")
    data = examples(stream, calib)
    router = fit(stream.router, data)
    controls = examples(stream, verify)
    dest = ROOT / "adapters/induction_mixture.pt"
    tmp = dest.with_suffix(".pending")
    torch.save(router.state_dict(), tmp)
    tmp.replace(dest)
    info.update(
        sha256=digest(dest),
        routed_parameters=sum(p.numel() for p in router.parameters()),
        seed=186211,
        calibration=len(calib),
        validation=len(verify),
        fit=review(router, data),
        audit=review(router, controls),
        seconds=round(time.monotonic() - clock, 2),
    )
    (ROOT / "results/induction_mixture.json").write_text(
        json.dumps(info, indent=2) + "\n", encoding="utf8"
    )
    print(info, flush=True)


if __name__ == "__main__":
    train()

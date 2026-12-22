"""Sparse choice of one participant reader per event.

The routing network uses the frozen general character table. Only selected
rows pass through the other layers of a reader. Training can afford both
readers and compares their predictions to independent role annotations.
"""

import json
from pathlib import Path
from random import Random

import torch
from torch import nn
from torch.nn import functional as F

from .concept_train import ROOT
from .continual import digest
from .neural_dialogue import restore
from .participant_net import ACTS, EDIT, FAMILY, LABELS, WIDTH, Reader, batch

BASE = "n1_participant_frames_v3"
SPECIAL = "n1_participant_frames_footing"
NAME = "n1_participant_frames_mix"
SEED = 347921


class Router(nn.Module):
    def __init__(self):
        super().__init__()
        self.projection = nn.Linear(WIDTH, 48)
        self.hidden = nn.Conv1d(48, 64, 5, padding=2)
        self.out = nn.Sequential(nn.Linear(128, 48), nn.GELU(), nn.Dropout(0.12), nn.Linear(48, 1))

    def forward(self, tokens, embedding):
        mask = tokens.ne(0).unsqueeze(-1).float()
        values = self.projection(embedding) * mask
        local = F.gelu(self.hidden(values.transpose(1, 2))).transpose(1, 2)
        pooled = torch.cat(((local * mask).sum(1) / mask.sum(1).clamp_min(1), (local * mask).amax(1)), 1)
        return self.out(pooled).flatten()


class Mixture(nn.Module):
    def __init__(self, base, expert, router):
        super().__init__()
        self.base = base
        self.expert = expert
        self.router = router

    @classmethod
    def load(cls, name):
        raw = restore(name)
        if raw["labels"] != LABELS or raw["sources"] != (BASE, SPECIAL):
            raise ValueError("wrong participant ensemble")
        if raw["hashes"] != weights():
            raise ValueError("participant weights changed")
        router = Router()
        router.load_state_dict(raw["gate"])
        return cls(Reader.load(BASE), Reader.load(SPECIAL), router).eval()

    def route(self, tokens):
        return self.router(tokens, self.base.emb(tokens)).gt(0)

    def forward(self, tokens):
        selected = self.route(tokens)
        if not selected.any():
            return self.base(tokens)
        if selected.all():
            return self.expert(tokens)
        # Match input order even when the two readers interleave.
        a, b = (torch.nonzero(mask).flatten() for mask in (~selected, selected))
        reverse = torch.cat((a, b)).argsort()
        first = self.base(tokens.index_select(0, a))
        second = self.expert(tokens.index_select(0, b))
        return tuple(
            torch.cat((left, right), 0).index_select(0, reverse)
            for left, right in zip(first, second, strict=True)
        )


def weights():
    return {key: digest(ROOT / "adapters" / (key + ".pt")) for key in (BASE, SPECIAL)}


def fits(output, rows):
    targets = (
        [FAMILY.index(z.family) for z in rows],
        [EDIT.index(z.edit) for z in rows],
        [ACTS.index(z.act) for z in rows],
        [z.bounds for z in rows],
        [z.persons for z in rows],
    )
    ok = torch.ones(len(rows), dtype=torch.bool)
    for idx, (logits, truth) in enumerate(zip(output[:5], targets, strict=True)):
        confidence, pred = logits.softmax(-1).max(-1)
        ok &= (
            ((pred == torch.tensor(truth)) & (confidence >= (0.82 if idx < 3 else 0.53)))
            .reshape(len(rows), -1)
            .all(1)
        )
    ok &= (output[5].gt(0) == torch.tensor([x.presence for x in rows]).bool()).all(-1)
    return ok


def examples(r, n):
    from .participant_frame_compose import sample as ordinary
    from .participant_frame_footing import sample as extension

    rows = []
    scope = []
    for _ in range(n):
        if r.random() < 0.22:
            rows.append(ordinary(r))
            scope.append(False)
        else:
            state = r.getstate()
            from_special = r.random() >= 0.52
            r.setstate(state)
            rows.append(extension(r))
            scope.append(from_special)
    return rows, torch.tensor(scope)


def train(steps=1100, size=36):
    path = ROOT / "adapters" / (NAME + ".pt")
    if path.exists():
        raise FileExistsError(path)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    r = Random(SEED)
    torch.manual_seed(SEED)
    base, expert = Reader.load(BASE), Reader.load(SPECIAL)
    gate = Router()
    net = Mixture(base, expert, gate)
    opt = torch.optim.AdamW(gate.parameters(), lr=0.0029, weight_decay=0.015)
    lr = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=0.00012)
    log = []
    for step in range(1, steps + 1):
        rows, scope = examples(r, size)
        ids = batch([x.text for x in rows])
        with torch.no_grad():
            a, b = fits(base(ids), rows), fits(expert(ids), rows)
            target = torch.where(a == b, scope, b)
            trust = torch.where(a == b, 0.35, 2.0)
            codes = base.emb(ids)
        pred = gate(ids, codes)
        loss = F.binary_cross_entropy_with_logits(pred, target.float(), weight=trust)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(gate.parameters(), 1, error_if_nonfinite=True)
        opt.step()
        lr.step()
        if step % 200 == 0 or step == steps:
            log.append([step, round(float(loss.detach()), 6)])
            print(log[-1], flush=True)
    net.eval()
    totals = torch.zeros(5, dtype=torch.long)
    with torch.inference_mode():
        for _ in range(48):
            rows, _ = examples(r, size)
            ids = batch([x.text for x in rows])
            a, b = fits(base(ids), rows), fits(expert(ids), rows)
            got = fits(net(ids), rows)
            which = net.route(ids)
            if not got.equal(torch.where(which, b, a)):
                raise AssertionError("batch selection drift")
            totals += torch.stack([t.sum() for t in (a, b, got, a | b, which)])
    sources = weights()
    result = dict(
        seed=SEED,
        parents=sources,
        steps=steps,
        batch=size,
        loss=log,
        rows=48 * size,
        parameters=sum(x.numel() for x in gate.parameters()),
        development=dict(
            zip(
                ("general", "scoped", "routed", "oracle", "scoped_invocations"),
                totals.tolist(),
                strict=True,
            )
        ),
        code=digest(Path(__file__)),
        scope="Fresh same-grammar rows. All labels, spans and confidence. Not open Chinese or full-dialogue success.",
    )
    with path.open("xb") as f:
        torch.save(
            dict(labels=LABELS, sources=(BASE, SPECIAL), hashes=sources, gate=gate.state_dict()), f
        )
    result["sha256"] = digest(path)
    (ROOT / "results" / ("participant_mix_" + NAME + ".json")).write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf8"
    )
    print(result, flush=True)


if __name__ == "__main__":
    train()

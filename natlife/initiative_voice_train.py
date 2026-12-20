"""Neural copy decoder for additions independent of the original reply."""

import json
import random
import time

import torch
from torch.nn import functional as F

from .concept_train import ROOT
from .continual import digest
from .dialogue_state import MAX_NAME, MOODS, ROLES
from .dialogue_voice import BOS, EOS, VARIANTS, DialogueVoice
from .initiative_model import SAY
from .initiative_phrases import PHRASES
from .timeline import symbols


def data():
    if set(PHRASES) != set(SAY) - {"quiet", "reply"}:
        raise ValueError("missing speech contexts")
    rows = []
    for category, phrases in PHRASES.items():
        if len(phrases) != VARIANTS:
            raise ValueError(category)
        for j, s in enumerate(phrases):
            if s.count("#") > 1:
                raise ValueError(s)
            for n in range(1, MAX_NAME + 1) if "#" in s else (0,):
                rows.append((SAY.index(category), j, n, s))
    return rows


def train(steps=2800):
    seed = 510
    rng = random.Random(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(2)
    rows = data()
    alphabet = [0, 0, EOS] + sorted(
        {x for _, _, _, text in rows for x in symbols(text.replace("#", ""))}
    )
    vocab = {v: i for i, v in enumerate(alphabet)}
    m = DialogueVoice(alphabet, 144, styles=SAY)
    seqs = []
    for label, v, size, text in rows:
        y = [BOS]
        for code in symbols(text):
            if code == ord("#") + 8:
                y.extend(range(len(alphabet), len(alphabet) + size))
            else:
                y.append(vocab[code])
        seqs.append(torch.tensor(y + [EOS]))
    targets = torch.nn.utils.rnn.pad_sequence(seqs, batch_first=True)
    features = torch.tensor([r[:3] for r in rows])
    groups = [[i for i, row in enumerate(rows) if row[0] == label] for label in range(2, len(SAY))]
    opt = torch.optim.AdamW(m.parameters(), lr=0.0038)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, 0.00024)
    start = time.monotonic()
    report = dict(
        steps=steps,
        seed=seed,
        rows=len(rows),
        utterances=len(set(r[-1] for r in rows)),
        parameters=sum(p.numel() for p in m.parameters()),
        log=[],
    )
    for i in range(1, steps + 1):
        chosen = [rng.choice(rng.choice(groups)) for _ in range(28)]
        y = targets[chosen]
        style, v, size = features[chosen].unbind(-1)

        def encoded(x, n):
            return F.one_hot(x, n).float()

        style = encoded(style, len(SAY))
        variant = encoded(v, VARIANTS)
        present = (torch.arange(MAX_NAME)[None] < size[:, None]).float()
        ctx = m.condition(
            style,
            torch.zeros(len(style), len(ROLES)),
            torch.zeros(len(style), len(MOODS)),
            variant,
            present,
        )
        logits, _ = m(ctx, y[:, :-1])
        loss = F.cross_entropy(logits.transpose(1, 2), y[:, 1:], ignore_index=0)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        sched.step()
        if i == 1 or i % 250 == 0 or i == steps:
            exact = ((logits.argmax(-1) == y[:, 1:]) | (y[:, 1:] == 0)).all(-1)
            row = dict(
                step=i,
                loss=round(float(loss.detach()), 6),
                correct=int(exact.sum()),
                elapsed=round(time.monotonic() - start, 1),
            )
            print(row, flush=True)
            report["log"].append(row)
    path = ROOT / "adapters" / "n1_initiative_voice.pt"
    tmp = path.with_suffix(".ready")
    torch.save(dict(model=m.state_dict(), alphabet=alphabet, styles=SAY), tmp)
    tmp.replace(path)
    report["sha256"] = digest(path)
    (ROOT / "results" / "train_n1_initiative_voice.json").write_text(
        json.dumps(report, indent=2), encoding="utf8"
    )


if __name__ == "__main__":
    train()

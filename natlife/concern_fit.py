"""Matched histories, changed participants, explicit withdrawal and a decaying connection."""

import json
from pathlib import Path

import torch
from torch.nn import functional as F

from .concept_train import ROOT
from .concern_context import ANGLES, MOVES, NAME, SIZE, SOURCE, Continuity
from .continual import digest
from .dialogue_state import MOODS


def samples(n):
    # The same surface move can refer back to entirely different histories.
    old = torch.rand(n, SIZE) * 0.025
    i = torch.randint(1, SIZE, (n,))
    old[torch.arange(n), i] = torch.rand(n) * 0.6 + 0.38
    old[torch.rand(n) < 0.19] = 0
    b = torch.rand(n) < 0.29
    old[b, -2] = torch.rand(int(b.sum())) * 0.4 + 0.58
    k = torch.randint(0, len(MOVES), (n,))
    m = torch.randint(1, len(MOODS), (n,))
    same = torch.rand(n) < 0.43
    m[same & (i < len(MOODS))] = i[same & (i < len(MOODS))]
    fresh = F.one_hot(m, SIZE).float()
    move = F.one_hot(k, len(MOVES)).bool()
    _, affect, bond, invite, new, event, _, _, extend = move.unbind(-1)
    cue = fresh * affect[:, None]
    cue[:, -2] = bond.float()
    cue[:, -1] = event.float()
    cue = cue * (torch.rand(n, 1) * 0.28 + 0.72)
    age = torch.rand(n)
    prior = torch.rand(n) < 0.5
    said = torch.rand(n) < 0.55
    x = torch.cat((move.float(), cue, torch.stack((age, prior.float(), said.float()), -1)), 1)
    same = (old * fresh).sum(1) * age > 0.38
    next_h = cue.clone()
    live = old * age[:, None]
    live[:, -1] *= ~bond
    carry = bond | invite | extend
    next_h = torch.maximum(next_h, live * (0.94 * carry.float())[:, None])
    next_h = torch.maximum(next_h, 0.23 * old * cue)
    gain = (next_h[:, 1:-2].amax(1) > 0.39) | (next_h[:, -1] > 0.39)
    src = torch.zeros(n, dtype=torch.long)
    src[affect | event] = SOURCE.index("replace")
    src[affect & same] = SOURCE.index("extend")
    src[carry & gain] = SOURCE.index("keep")
    angle = torch.zeros(n, dtype=torch.long)
    angle[next_h[:, -2] > 0.42] = ANGLES.index("bond")
    angle[next_h[:, -1] > 0.42] = ANGLES.index("episode")
    angle[next_h[:, 1:5].amax(1) > 0.42] = ANGLES.index("empathy")
    angle[next_h[:, 5:7].amax(1) > 0.42] = ANGLES.index("delight")
    angle[new] = ANGLES.index("fresh")
    repeat = prior & said & (affect & same | carry & gain)
    return (x, old), (next_h, src, angle, repeat.float())


def run(seed=843291, steps=5400):
    dst = ROOT / "adapters" / (NAME + ".pt")
    report = ROOT / "results" / ("train_" + NAME + ".json")
    if dst.exists() or report.exists():
        raise FileExistsError(dst)
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    m = Continuity()
    opt = torch.optim.AdamW(m.parameters(), lr=0.0036)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=0.00021)
    stats = []
    for i in range(1, steps + 1):
        x, (state, source, angle, repeated) = samples(320)
        h, s, a, r = m(*x)
        loss = (
            48 * F.mse_loss(h, state)
            + F.cross_entropy(s, source)
            + F.cross_entropy(a, angle)
            + 0.65 * F.binary_cross_entropy_with_logits(r[:, 0], repeated)
        )
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        if i % 900 == 0:
            with torch.no_grad():
                x, (state, source, angle, repeated) = samples(4096)
                h, s, a, r = m(*x)
                entry = dict(
                    step=i,
                    mae=round(float((h - state).abs().mean()), 6),
                    source=int((s.argmax(1) == source).sum()),
                    angle=int((a.argmax(1) == angle).sum()),
                    repetition=int(((r[:, 0] > 0) == repeated).sum()),
                )
                stats.append(entry)
                print(entry, flush=True)
    with dst.open("xb") as f:
        torch.save(dict(schema=(MOVES, ANGLES, SOURCE, MOODS), model=m.state_dict()), f)
    report.write_text(
        json.dumps(
            dict(
                seed=seed,
                steps=steps,
                validation=4096,
                stats=stats,
                source=digest(Path(__file__)),
                model=digest(ROOT / "concern_context.py"),
                sha256=digest(dst),
                parameters=sum(p.numel() for p in m.parameters()),
            ),
            indent=2,
        )
        + "\n",
        encoding="utf8",
    )


if __name__ == "__main__":
    run()

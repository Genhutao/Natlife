"""Teach a recurrent continuation policy on trajectories, including cancellation after a draft."""

import json
from random import Random

import torch
from torch.nn import functional as F

from .afterthought import ACTIONS
from .concept_train import ROOT
from .continual import digest
from .dialogue_state import MOODS
from .narrative import MOVES, NextPart, code
from .neural_dialogue import restore


def trajectory(rng, cues):
    story = rng.random() < 0.52
    cue = "story" if story else rng.choice([k for k in cues if k != "story"])
    mood = rng.choice(MOODS)
    short = rng.random() < 0.10
    available = story or rng.random() < 0.16
    n = 0
    ended = False
    considered = False
    inputs = []
    labels = []
    for t in range(6):
        if rng.random() < 0.052:
            available = False
        if rng.random() < 0.045:
            short = True
        proposed = (
            rng.choice(ACTIONS)
            if not story
            else rng.choice(("story", "story", "consider", "quiet", "inherit"))
        )
        spoken = bool(n)
        if short or ended or (story and not available):
            move = "quiet"
            ended = True
        elif story:
            if n == 0 and not considered and mood in ("anxious", "angry", "lonely", "sad"):
                move = "consider"
                considered = True
            elif n == 0:
                move = "wonder"
                n += 1
            elif n == 1 and not considered and mood not in ("happy", "relieved"):
                move = "consider"
                considered = True
            elif n == 1:
                move = "ending"
                n += 1
            else:
                move = "quiet"
                ended = True
        else:
            move = "proposal"
            if proposed == "consider":
                considered = True
            elif proposed in ("quiet", "inherit"):
                ended = True
            else:
                n += 1
                ended = True
        inputs.append(code(cues, cue, proposed, mood, available, spoken, short, rng.uniform(0.35, 1.0)))
        labels.append(MOVES.index(move))
    return inputs, labels


def batch(rng, cues, n=48):
    x, y = zip(*(trajectory(rng, cues) for _ in range(n)), strict=True)
    return torch.tensor(x), torch.tensor(y)


def train():
    seed = 16328
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    rng = Random(seed)
    cues = restore("n1_shared_memory")["cues"]
    net = NextPart(cues)
    opt = torch.optim.AdamW(net.parameters(), lr=0.004)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 1800, 0.00045)
    logs = []
    for i in range(1, 1801):
        x, y = batch(rng, cues)
        opt.zero_grad(set_to_none=True)
        logits, _ = net(x)
        loss = F.cross_entropy(logits.transpose(1, 2), y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        sched.step()
        if i % 300 == 0:
            with torch.no_grad():
                a, b = batch(Random(16410), cues, 512)
                correct = net(a)[0].argmax(-1) == b
                row = dict(
                    step=i,
                    loss=round(float(loss), 5),
                    whole=int(correct.all(1).sum()),
                    ticks=int(correct.sum()),
                )
                print(row, flush=True)
                logs.append(row)
    path = ROOT / "adapters/n1_narrative.pt"
    torch.save(dict(cues=cues, actions=ACTIONS, moves=MOVES, model=net.state_dict()), path)
    report = dict(
        seed=seed,
        steps=i,
        parameters=sum(p.numel() for p in net.parameters()),
        data=digest(ROOT / "narrative_train.py"),
        sha256=digest(path),
        log=logs,
    )
    (ROOT / "results/train_n1_narrative.json").write_text(json.dumps(report, indent=2), encoding="utf8")


if __name__ == "__main__":
    train()

"""Generate counterfactual episodes with competing, recently corrected and absent cues."""

import json
from random import Random

import torch
from torch.nn import functional as F

from .afterthought import ACTIONS, STYLES, TOPICS, Choice
from .concept_train import ROOT
from .continual import digest
from .dialogue_state import MOODS
from .neural_dialogue import restore

RELATED = {
    "fog": ("lost", "destination"),
    "rain": ("rendezvous", "destination"),
    "adventure": ("destination", "story"),
    "open_box": ("gift",),
    "reunion": ("wait",),
    "activity": ("food", "hold"),
}
PAUSE = (
    "thanks",
    "goodnight",
    "farewell",
    "interrupt",
    "your_apology",
    "my_name",
    "your_name",
    "identity",
)


def sample(rng, cues):
    r = rng.random()
    cue = rng.choice(TOPICS if r < 0.35 else tuple(RELATED) if r < 0.62 else cues)
    mood = rng.choice(MOODS)
    short = rng.random() < 0.11
    age = rng.choice((0, 0, 0, 0, 1, 1, 2))
    sent = age > 0 and rng.random() < 0.31
    access = []
    for item in TOPICS:
        if item == cue and rng.random() < 0.87:
            row = (rng.uniform(0.8, 1.0), 1.0)
        elif rng.random() < 0.40:
            row = (rng.uniform(0.25, 1.0), 1.0 / rng.randint(2, 9))
        else:
            row = (0.0, 0.0)
        access.append(row)
    target = "inherit"
    if short or age >= 2 or sent or cue.startswith(("ask_", "erase_")) or cue in PAUSE:
        target = "quiet"
    elif cue in TOPICS or cue in RELATED:
        score = {}
        for item, (strength, recency) in zip(TOPICS, access, strict=True):
            if item == cue and recency == 1.0:
                score[item] = strength + 1.0
            elif item in RELATED.get(cue, ()) and strength > 0.47 and recency >= 0.2:
                score[item] = recency * strength
        target = "quiet"
        if score:
            topic = max(score, key=score.get)
            if mood in ("angry", "sad", "anxious", "lonely") and topic not in ("lost", "hold", "wait"):
                target = "quiet"
            elif age == 0 and (cue != topic or topic in ("hold", "destination", "food", "wait")):
                target = "consider"
            else:
                target = topic
    return (
        cues.index(cue),
        MOODS.index(mood),
        [float(short), float(age), float(sent)],
        access,
        ACTIONS.index(target),
    )


def batch(rng, cues, n):
    return tuple(torch.tensor(col) for col in zip(*(sample(rng, cues) for _ in range(n)), strict=True))


def train():
    torch.set_num_threads(1)
    seed = 7983
    rng = Random(seed)
    torch.manual_seed(seed)
    cues = restore("n1_props_memory")["cues"]
    net = Choice(cues)
    styles = torch.tensor(
        [
            [STYLES.index(f"{cue}_{topic}" if f"{cue}_{topic}" in STYLES else topic) for topic in TOPICS]
            for cue in cues
        ]
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.004)
    total = 3200
    decay = torch.optim.lr_scheduler.CosineAnnealingLR(opt, total, 0.0003)
    logs = []
    for step in range(1, total + 1):
        *x, y = batch(rng, cues, 96)
        opt.zero_grad(set_to_none=True)
        policy, phrase = net(*x)
        loss = F.cross_entropy(policy, y) + 0.23 * F.cross_entropy(
            phrase.flatten(0, 1), styles[x[0]].flatten()
        )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        decay.step()
        if step % 400 == 0:
            with torch.inference_mode():
                *a, b = batch(Random(91101), cues, 1024)
                logits, _ = net(*a)
                rec = dict(
                    step=step, loss=round(float(loss), 5), right=int((logits.argmax(-1) == b).sum())
                )
                logs.append(rec)
                print(rec, flush=True)
    path = ROOT / "adapters/n1_afterthought.pt"
    torch.save(
        dict(model=net.state_dict(), cues=cues, actions=ACTIONS, moods=MOODS, styles=STYLES), path
    )
    (ROOT / "results/train_n1_afterthought.json").write_text(
        json.dumps(
            dict(
                sha256=digest(path),
                seed=seed,
                steps=total,
                parameters=sum(p.numel() for p in net.parameters()),
                data=digest(ROOT / "afterthought_train.py"),
                log=logs,
            ),
            indent=2,
        ),
        encoding="utf8",
    )


if __name__ == "__main__":
    train()

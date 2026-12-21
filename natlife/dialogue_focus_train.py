"""Training-only policy targets for changing the subject and revisiting an interrupted question."""

import json
import time

import torch
from torch.nn import functional as F

from .attention_plan import AFFINITIES, DRIVE, OUTPUTS, QUESTS, TOPICS, FocusPolicy
from .concept_train import ROOT
from .continual import digest
from .growth_language import QUESTIONS


def lesson(topic, last, interest, gap, role, current):
    if gap > 3:
        last = "pass"
    if current:
        return "evidence", "replace", "other"
    if topic == "pass" or topic in QUESTIONS or topic == "next":
        return "pass", "drop", "other"
    if role and topic in (
        "affection",
        "about",
        "company",
        "understand",
        "state",
        "listening",
        "interests",
        "reason",
        "reciprocal",
        "brief",
    ):
        return "pass", "drop", "other"
    if topic in ("warmth", "compliment"):
        return topic, "drop", "other"
    if topic == "listening":
        return topic, "drop", "listen"
    if topic == "hesitation":
        return topic, "retain", "other"
    if topic == "interests":
        return interest, "replace", "other"
    if topic in QUESTS:
        signal = {
            "company": "companion",
            "about": "identity",
            "affection": "affection",
            "understand": "understand",
        }.get(topic, "other")
        return topic, "replace", signal
    if topic == "reciprocal":
        return (interest if last in AFFINITIES or last == "pass" else last), "replace", "other"
    if last == "pass":
        return (
            ("which", "drop", "other") if topic in ("rephrase", "clarify") else ("pass", "drop", "other")
        )
    if topic == "example" and last in ("ability", "continuity"):
        return "example_links", "retain", "other"
    if topic == "example" and last == "company":
        return "example_company", "retain", "other"
    if topic in ("example", "reason") and last in AFFINITIES:
        return topic + "_" + last.split("_")[0], "retain", "other"
    if topic == "brief" and last in ("understand", "ability", "company", "affection"):
        return (
            {"affection": "short_affection", "company": "short_company"}.get(last, "short_yes"),
            "retain",
            "other",
        )
    if topic == "reason" and last not in ("definition", "limits"):
        return "pass", "retain", "other"
    return last, "retain", "other"


def batch(b):
    t = torch.randint(len(TOPICS), (b,))
    t[: b // 3] = torch.tensor(
        [
            TOPICS.index(x)
            for x in ("brief", "rephrase", "example", "repeat", "interests", "reason", "clarify")
        ]
    )[torch.randint(7, (b // 3,))]
    p = torch.randint(len(QUESTS), (b,))
    a = torch.rand(b, 4)
    # Encourage fresh and previously reinforced preferences; uncertain ties are legitimate.
    a = a.softmax(-1)
    a = a * 0.4 + 0.6 * F.one_hot(a.argmax(1), 4)
    gap = torch.randint(1, 9, (b,))
    gap[: b // 2] = 1
    role = torch.rand(b) < 0.27
    active = torch.rand(b) < 0.16
    lessons = [
        lesson(TOPICS[i], QUESTS[j], AFFINITIES[k], g, r, e)
        for i, j, k, g, r, e in zip(
            t.tolist(),
            p.tolist(),
            a.argmax(1).tolist(),
            gap.tolist(),
            role.tolist(),
            active.tolist(),
            strict=True,
        )
    ]
    x = (
        F.one_hot(t, len(TOPICS)).float(),
        F.one_hot(p, len(QUESTS)).float(),
        a,
        gap / 8,
        role.float(),
        active.float(),
    )
    y = [torch.tensor([labels.index(row[i]) for row in lessons]) for i, labels in enumerate(OUTPUTS)]
    return x, y


def agenda_batch(b):
    score = torch.rand(b)
    score[: b // 2] = 0.87 + score[: b // 2] * 0.13
    depth = torch.randint(1, 7, (b,))
    lag = torch.randint(0, 7, (b,))
    ticks = torch.randint(0, 5, (b,))
    free, evidence, sent, opened = (
        torch.rand(4, b) < torch.tensor([[0.86], [0.79], [0.18], [0.88]])
    ).unbind()
    x = torch.stack((score, depth / 6, lag / 6, ticks / 4, free, evidence, sent, opened), 1)
    allowed = free & evidence & ~sent & opened & (lag <= 3) & (score > 0.79)
    reviewing = (depth >= 3) & (ticks == 0)
    return x, torch.where(allowed, torch.where(reviewing, 1, 2), 0)


def train():
    torch.set_num_threads(1)
    steps = 12500
    torch.manual_seed(91727)
    net = FocusPolicy()
    opt = torch.optim.AdamW(net.parameters(), lr=0.004)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, 0.00018)
    start = time.monotonic()
    report = dict(
        seed=91727, steps=steps, batch=220, source=digest(ROOT / "dialogue_focus_train.py"), log=[]
    )
    for i in range(1, steps + 1):
        x, y = batch(220)
        agenda, gold = agenda_batch(220)
        outputs = net(*x)
        move = net.agenda(agenda)
        loss = sum(F.cross_entropy(a, b) for a, b in zip(outputs, y, strict=True)) + F.cross_entropy(
            move, gold
        )
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sch.step()
        if i % 400 == 0 or i in (1, steps):
            row = dict(
                step=i,
                elapsed=round(time.monotonic() - start, 1),
                correct=[
                    int((a.argmax(1) == b).sum())
                    for a, b in zip((*outputs, move), (*y, gold), strict=True)
                ],
            )
            report["log"].append(row)
            print(row, flush=True)
    path = ROOT / "adapters/n1_focus_dialogue.pt"
    torch.save(dict(model=net.state_dict(), labels=(TOPICS, QUESTS, OUTPUTS, DRIVE)), path)
    report["sha256"] = digest(path)
    (ROOT / "results/train_n1_focus_dialogue.json").write_text(
        json.dumps(report, indent=2), encoding="utf8"
    )


if __name__ == "__main__":
    train()

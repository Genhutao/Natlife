"""Cross-task speech and contrasts for changing the target of a short focus."""

import json
from collections import Counter
from hashlib import sha256
from random import Random
from time import monotonic

import torch
from torch.nn import functional as F

from .concept_train import ROOT
from .continual import digest
from .neural_dialogue import restore
from .occasion_binding_fit import collision
from .occasion_clauses import clause
from .occasion_lessons import QUESTIONS as ALTERNATES
from .occasion_lessons import TAG, draw
from .occasion_pivot import ACTIONS, Pivot
from .occasion_pivot import NAME as BASE
from .occasion_pivot_fit import QUESTIONS
from .occasion_pivot_fit import sample as replay
from .occasion_variants import pick
from .reading_replay import norm
from .timeline import batch_text

NAME = "n1_occasion_subject"


def sample(r):
    def p(x):
        return pick(r, x)

    k = r.random()
    if k < 0.61:
        return replay(r)
    if k < 0.71:
        return clause(r)[0][0][0], ACTIONS.index("new")
    if k < 0.77:
        return next(collision(r))[0][0], ACTIONS.index("new")
    key = r.choice((*QUESTIONS, "food", "food"))
    q = p(r.choice([QUESTIONS[key], ALTERNATES[key]]))
    end = p("||？|呀|啊|呢|了没|来着？|来着|吗|嘛|吧|呀？|了？|呢？")
    if r.random() < 0.41:
        who = TAG.sub(r"\2", draw(r, "person"))
        loc = TAG.sub(r"\2", draw(r, "place"))
        context = p(
            "这周|前天|昨天|前两天|今天上午|今天|大前天|午饭|晚上|下午|早上|昨晚|晚餐|晚饭|中午|昨儿|深夜|七天前|十一天前|今早|下雨那天|大晴天|下雪时"
        )
        if key not in ("place", "person") and r.random() < 0.8:
            context = r.choice(
                [
                    p("我跟|我和|和|跟|我同") + who,
                    p("我在|在|去|到了|到") + loc,
                    p("跟|我和|我跟") + who + "在" + loc,
                ]
            )
        return context + p("|||那回，|那次，|的时候，") + q + end, ACTIONS.index("new")
    if r.random() < 0.3:
        lead = p(
            "如果|你明天想|我没说过|我想问她|如果是你|你会想知道|推荐一下|猜猜他|我明天应该|他说|你决定|你为什么会问|你想问|复述：|小孩说|请把下面的话重复一遍，|昨天他说|我不知道他|她没问过|你还想问我"
        )
        return lead + q + end, 0
    lead = p(
        "||||||所以|刚才|刚刚|那|那我|还记得|你记得|你还记不记得|想想|你猜|方才|那一次|那顿|那一趟|那一回|之前|上次|先前|刚才说的|我刚刚说|我说过|回想一下，"
    )
    return lead + q + end, ACTIONS.index(key)


def train(seed=479478, steps=1500, batch=48):
    torch.set_num_threads(2)
    torch.manual_seed(seed)
    rng = Random(seed)
    parent = restore(BASE)
    paths = (
        *parent["meta"]["sources"],
        "occasion_subject_fit.py",
        "occasion_clauses.py",
        "occasion_binding_fit.py",
        "occasion_aspect.py",
        "occasion_pivot.py",
        "occasion_pivot_fit.py",
        "affective_data.py",
        "stance_lessons.py",
        "role_continuity_lessons.py",
        "participant_frame_lessons.py",
        "social_subject_lessons.py",
        "theatre_data.py",
    )
    refs = {k: digest(ROOT / k) for k in paths}
    dst = ROOT / "adapters" / (NAME + ".pt")
    result = ROOT / "results" / ("train_" + NAME + ".json")
    if dst.exists() or result.exists():
        raise FileExistsError(dst)
    net = Pivot.load().train()
    seen = set(parent["examples"])
    opt = torch.optim.AdamW(net.parameters(), lr=0.00029, weight_decay=0.009)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=0.00003)
    start = monotonic()
    log = []
    counter = Counter()
    for i in range(1, steps + 1):
        seq = []
        while len(seq) < batch:
            s, k = sample(rng)
            if s and len(s) <= 80:
                seq.append((s, k))
        sentences, classes = zip(*seq, strict=True)
        seen.update(sha256(norm(s).encode()).hexdigest() for s in sentences)
        ids = batch_text(sentences)[0]
        mask = (ids >= 8) & (torch.rand(ids.shape) < 0.012)
        y = torch.tensor(classes)
        logits = net(ids.masked_fill(mask, 3))
        loss = F.cross_entropy(logits, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        sched.step()
        pred = logits.detach().argmax(-1)
        counter.update(
            n=batch,
            correct=int(pred.eq(y).sum()),
            irrelevant=int((y == 0).sum()),
            false_target=int(((y == 0) & (pred != 0)).sum()),
            referent=int((y > 1).sum()),
            referent_correct=int(((y > 1) & (y == pred)).sum()),
        )
        if i == 1 or i % 400 == 0 or i == steps:
            row = dict(
                step=i,
                elapsed=round(monotonic() - start, 3),
                loss=round(float(loss.detach()), 5),
                **counter,
            )
            log.append(row)
            print(row, flush=True)
            counter.clear()
    if refs != {k: digest(ROOT / k) for k in paths}:
        raise ValueError("course changed")
    info = dict(
        name=NAME,
        parent=digest(ROOT / "adapters" / (BASE + ".pt")),
        seed=seed,
        steps=steps,
        batch=batch,
        trainable=sum(p.numel() for p in net.parameters()),
        seen=len(seen),
        ledger=sha256("".join(sorted(seen)).encode()).hexdigest(),
        sources=refs,
        log=log,
    )
    with dst.open("xb") as f:
        torch.save(dict(model=net.state_dict(), meta=info, actions=ACTIONS, examples=sorted(seen)), f)
    result.write_text(json.dumps(dict(info, sha256=digest(dst)), indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    train()

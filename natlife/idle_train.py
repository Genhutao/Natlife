"""Learn the next action from a changing partner state on a tick with no input text."""

import json
import random
import time
from dataclasses import asdict

import torch

from .concept_eval import load
from .concept_train import (
    CONFIG,
    MOODS,
    ROOT,
    Sample,
    batch,
    diverse,
    objective,
    tokens,
)
from .continual import digest
from .depth_train import depth_case
from .turn_curriculum import PEOPLE, natural_sample

# Synthetic teacher labels. The model does not receive these rules or labels at inference.
SIGNALS = {
    **MOODS,
    "安静": "停",
    "倾听": "听",
    "陪伴": "陪",
    "失败": "查",
    "完成": "停",
    "继续": "做",
}
TRAIN_PEOPLE = PEOPLE[:-6]


def episode(rng, n, *, test=False, change=None, stale=False, varied=False, align=None):
    a, b, c, d = rng.sample(PEOPLE[-6:] if test else TRAIN_PEOPLE, 4)
    old, new, distraction = rng.sample(list(SIGNALS), 3)
    if change is not None:
        old, new = change

    if varied and rng.random() < 0.45:
        from .concept_train import names

        a, b, c, d = rng.sample(names(False), 4)

    def signal(person, state):
        if state in MOODS:
            fmt = ("{}感到{}。", "{}有点{}。", "{}现在很{}。", "{}感觉{}。")
            alt = "{}今天很{}。"
        elif state in ("安静", "倾听", "陪伴"):
            fmt = ("{}只想要{}。", "{}需要{}。", "{}希望得到{}。")
            alt = "{}更想要{}。"
        else:
            fmt = ("{}的任务状态是{}。", "{}反馈任务{}。", "{}报告工作{}。")
            alt = "{}说任务状态为{}。"
        if varied:
            fmt += (
                "{}现在是{}。",
                "{}说现在{}。",
                "{}的状态为{}。",
                "{}今天{}。",
                "{}目前是{}。",
                "{}表示{}。",
            )
        if align is not None:
            fmt += (
                "{}希望{}。",
                "{}更需要{}。",
                "{}想要{}。",
                "{}真的想要{}。",
                "{}现在更想{}。",
                "{}的进度为{}。",
                "{}说工作状态为{}。",
                "{}目前任务状态为{}。",
                "{}今天觉得{}。",
                "{}告诉我{}。",
            )
        return (alt if test else rng.choice(fmt)).format(person, state)

    def pair(x, y):
        if varied and rng.random() < 0.6:
            return rng.choice(
                ("{}跟{}是搭档。", "{}与{}同组。", "{}和{}是伙伴。", "{}和{}是队友。", "{}的伙伴是{}。")
            ).format(x, y)
        return (
            "{}与{}是搭档。"
            if test
            else rng.choice(("{}的搭档是{}。", "{}和{}同组。", "{}跟{}是队友。"))
        ).format(x, y)

    facts = [
        ("partner", pair(a, b)),
        ("other", pair(c, d)),
        ("old", signal(b, old)),
        ("noise", signal(d, distraction)),
    ]
    for _ in range(n - 7):
        facts.append(("noise", signal(rng.choice((c, d)), rng.choice(list(SIGNALS)))))
    rng.shuffle(facts)
    facts.insert(0, ("prior", "接下来聊" + c + "。"))
    facts.insert(
        rng.randint(next(i for i, (k, _) in enumerate(facts) if k == "old") + 1, len(facts)),
        ("now", signal(b, new)),
    )
    topic = (
        "现在谈谈{}。" if test else rng.choice(("我指的是{}。", "接下来聊{}。", "现在聊聊{}。"))
    ).format(a)
    if varied and rng.random() < 0.65:
        topic = rng.choice(
            (
                "现在说说{}。",
                "再谈谈{}。",
                "刚才提到{}。",
                "接着谈谈{}。",
                "刚才说的是{}。",
                "先聊聊{}。",
            )
        ).format(a)
    facts.insert(1 if stale else len(facts) - rng.randint(0, 2), ("topic", topic))
    order = [k for k, _ in facts]
    if align is not None:
        align.append(
            (
                order.index("topic"),
                order.index("partner"),
                order.index("now"),
                order.index("old"),
                a,
                b,
                new,
                old,
            )
        )
    return Sample(
        [v for _, v in facts],
        None,
        "问" if stale else SIGNALS[new],
        n if stale else order.index("partner"),
        -100 if stale else order.index("now"),
        n if stale else order.index("topic"),
        (True, True, True),
        "idle",
    )


def train(steps=1600, varied=False):
    torch.set_num_threads(4)
    torch.manual_seed(245)
    rng = random.Random(245)
    parent = ROOT / "adapters" / "n1_depth.pt"
    path = ROOT / "adapters" / ("n1_signals.pt" if varied else "n1_idle.pt")
    m = load(parent).train()
    m.tok_emb.requires_grad_(False)
    opt = torch.optim.AdamW(
        (p for p in m.parameters() if p.requires_grad), lr=0.00025 if varied else 0.00038
    )
    teacher = load(parent).requires_grad_(False) if varied else None
    report = dict(
        varied=varied, seed=245, steps=steps, rows=24 * steps, parent_sha256=digest(parent), log=[]
    )
    start = time.perf_counter()
    for step in range(1, steps + 1):
        n = rng.choice([8, 9, 12, 16, 24])
        samples = [
            episode(rng, n, stale=rng.random() < 0.16, varied=varied)
            if i < 10
            else depth_case(rng, n)
            if i < 15
            else diverse(rng, n - 8)
            if i < 20
            else natural_sample(rng, n, Sample, MOODS, tokens, True)
            for i in range(24)
        ]
        x, l, q, ql = batch(samples)
        out = m(q, ql, memory=m.remember(x, l))
        loss, acc = objective(out, samples)
        if varied:
            # Rehearse the previous model's lexical reads on non-idle streams.
            import torch.nn.functional as F

            sl = slice(10, None)
            ref = teacher(q[sl], ql[sl], memory=teacher.remember(x[sl], l[sl]))
            for key in ("focus", "first", "second", "logits"):
                loss = loss + 0.18 * F.kl_div(
                    out[key][sl].log_softmax(-1), ref[key].softmax(-1), reduction="batchmean"
                )
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1, error_if_nonfinite=True)
        opt.step()
        if step == 1 or step % 100 == 0:
            row = dict(
                step=step,
                loss=round(loss.item(), 4),
                accuracy=round(acc.item(), 3),
                elapsed=round(time.perf_counter() - start, 2),
            )
            report["log"].append(row)
            print(row, flush=True)
    torch.save(
        dict(
            config=asdict(CONFIG),
            model=m.state_dict(),
            mixed=True,
            natural=True,
            adaptive=True,
            steps=steps,
            seed=245,
        ),
        path,
    )
    report["sha256"] = digest(path)
    (ROOT / "results" / f"train_{path.stem}.json").write_text(
        json.dumps(report, indent=2), encoding="utf8"
    )


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--varied", action="store_true")
    varied = ap.parse_args().varied
    train(2600 if varied else 1600, varied)

"""Distinguish a scheduled venue from a carrier, person or object at the same address."""

import json
import random
from pathlib import Path

import torch
from torch.nn import functional as F

from .claims import SCHEMA, ClaimReader
from .claims_lessons import pick, render
from .claims_pairs import contrast
from .claims_train import batch
from .claims_wide import EVENTS, FIRST, noun, sample
from .concept_train import ROOT
from .continual import digest
from .statement_source_course import item, name, site
from .statement_source_spans import entity


def group(r):
    p = lambda s: pick(r, s)
    where = entity(r, site, (2, 2, 3, 4))
    actor = r.choice((noun(r), entity(r, name), p("小|阿|老|大") + name(r)))
    obj = entity(r, item, (1, 2, 3, 4, 5))
    meeting = r.choice(FIRST) + r.choice(EVENTS)
    verb = p(
        "就在|是在|在|还在|目前在|现在在|原来在|依然在|刚才在|仍在|现在就待在|今天在|刚刚在|此刻在|刚才还在|暂时在|昨天在|目前还在|又到了|已经到了|正好在|在|在|现在在"
    )
    tail = p("那儿。|。|。|。||呢|哦|了|那边|那里|啊")
    yield render(actor + verb + where + tail)
    yield render(obj + p("放在|现在放在|搁在|现在在|在|放到|留在|存放在|暂时搁在") + where + tail)
    yield render(
        "X" + verb + "V" + p("办|开|举办|举行|举行的|碰头|办的|进行|开幕") + tail,
        "statement",
        "venue",
        "individual",
        meeting,
        where,
    )
    yield render(
        p("听说|据说|听讲|P说|P讲，|P刚说，|听人说|据P说，|P说过")
        + "X"
        + verb
        + "V"
        + p("办|开|举办|举行|举行的|碰头|办的|进行|开幕")
        + tail,
        "report",
        "venue",
        "individual",
        meeting,
        where,
        actor,
    )
    yield render(
        p("这次|你知道|那|")
        + "X"
        + p(
            "在什么地方举行|定在什么地点|的举办地是哪|在哪办|在哪里举行|最终在哪开幕|的会场是哪里|在何处举办|在哪边举行"
        )
        + "？",
        "ask",
        "venue",
        "individual",
        meeting,
    )
    s = p(
        "X这回躲在哪里|X目前在哪儿|X在哪里|X和他一起去哪里了|X收在哪里|X现在在哪里呀|X在等谁|X在他手上|X是放在什么地方|X放哪边了|X想吃什么|X准备怎么过生日|X生日打算请谁|X的朋友会怎么叫我|X会怎么称呼她|X到底想在哪儿见面|X过生日最喜欢干什么|X过生日喜欢吃哪种点心|X在门口等我|X心里在想谁|X的地点发生了什么事|X昨天在考虑什么|X的家就在这里"
    )
    yield render(s.replace("X", r.choice((actor, obj, "你", "我"))) + p("？|。|呢||啊"))


def run(steps=1700, seed=176635):
    parent = "n1_claims_pairs"
    name = "n1_claims_scene"
    path = ROOT / "adapters" / (name + ".pt")
    report = ROOT / "results" / ("train_" + name + ".json")
    if path.exists() or report.exists():
        raise FileExistsError(path)
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    r = random.Random(seed)
    net = ClaimReader.load(parent).train()
    net.emb.requires_grad_(False)
    params = [p for p in net.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=0.00034, weight_decay=0.006)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=0.00004)
    progress = []
    seen = right = 0
    for i in range(1, steps + 1):
        rows = (
            [it for _ in range(2) for it in group(r)]
            + [it for _ in range(2) for it in contrast(r)]
            + [sample(r) for _ in range(10)]
        )
        x, y = batch(rows)
        out = net(*x)
        loss = sum(
            F.cross_entropy(z, v, label_smoothing=0.006) for z, v in zip(out[:3], y[:3], strict=True)
        )
        ptr = F.cross_entropy(out[-1].flatten(0, 1), y[-1].flatten(), reduction="none")
        loss += 2 * (ptr * torch.where(y[-1].flatten() > 0, 2.0, 0.5)).mean()
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
        opt.step()
        sched.step()
        with torch.no_grad():
            seen += len(rows)
            right += int(
                torch.stack(
                    [
                        (z.argmax(-1) == v).view(len(rows), -1).all(-1)
                        for z, v in zip(out, y, strict=True)
                    ]
                )
                .all(0)
                .sum()
            )
        if i % 200 == 0 or i == steps:
            progress.append(dict(step=i, count=seen, correct=right))
            print(progress[-1], flush=True)
            seen = right = 0
    torch.save(dict(model=net.state_dict(), schema=SCHEMA), path)
    report.write_text(
        json.dumps(
            dict(
                seed=seed,
                steps=steps,
                items=steps * 32,
                progress=progress,
                parent=digest(ROOT / "adapters" / (parent + ".pt")),
                source=digest(Path(__file__)),
                sha256=digest(path),
                scope="Synthetic scope transfer after finding interference on the browser task.",
            ),
            indent=2,
        )
        + "\n",
        encoding="utf8",
    )


if __name__ == "__main__":
    run()

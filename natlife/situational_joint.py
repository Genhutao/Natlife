"""Joint requests, revocation and standalone activity contrast."""

import json
from random import Random
from time import monotonic

import torch
from torch.nn import functional as F

from .concept_train import ROOT
from .continual import digest
from .situational_augment import NOUNS, new_limit
from .situational_contrast import flexible
from .situational_lessons import ASK_GOAL, ASK_LIMIT, Lesson, pick, prefix
from .situational_net import SCHEMA, SituationNet
from .situational_train import batch, bindings

NAME = "n1_situational_joint"
BASE = "n1_situational_contrast"


def joint(r):
    roll = r.random()
    if roll < 0.55:
        return flexible(r)
    route = r.choices(("focus", "first", "second", "named", "other", "last"), (55, 13, 5, 17, 5, 5))[0]
    key = pick(r, NOUNS) if route == "named" else ""
    start = prefix(r, route, key) if route != "focus" or r.random() < 0.24 else ""
    end = pick(r, "？|呢|！|呀|吗|啊||。|？|呢？")
    which = pick(
        r,
        "前面那个|原来那个|我的|我提到的|我先前的|我刚才那个|我刚说的|我的那个|我原先的|我当时的|我之前的|我打算的|之前的|原先的|我现在的|刚刚说到的|刚说的|之前那个|我刚提的|最初那个|那个|当前的|刚才说的|我说过的|眼下的|这一项|前面提到的|现在的|",
    )
    goal = pick(r, "计划|目标|任务|打算|安排|想法|计划|目标|计划|目标")
    limit = pick(r, "限制|困难|顾虑|难处|麻烦|条件|难点|障碍|问题|阻碍|不便|困难|限制")
    if roll < 0.72:
        pair = goal + pick(r, "和|还有|与|、|以及|跟|和|和|和") + limit
        right = pick(
            r,
            "分别是啥|都有哪些|各是什么|你还记得吗|是什么|分别是什么|能再说一次吗|还能说一下吗|能说说吗|各自是什么|都列一下|都讲一遍|分别指什么|各是啥|都是什么来着|能否一起说下|有哪些呢|请一起讲讲|分别说说看|是什么来着|你可以概括一下吗",
        )
        left = pick(
            r,
            "说下|说一说|你还记得|麻烦回忆一下|列出来|请列出|能否简述|告诉我|帮我回忆|把|说说|我想知道|回忆一下|",
        )
        text = which + pair + right if r.random() < 0.59 else left + which + pair
        if r.random() < 0.22:
            text = pick(r, ASK_GOAL) + pick(r, "，|，还有|，再说说|，另外|，以及") + pick(r, ASK_LIMIT)
        return Lesson(start + text + end, "ask_both", route, key)
    if roll < 0.82:
        text = r.choice(
            (
                which
                + goal
                + pick(
                    r,
                    "是什么|是啥来着|是做什么|你记得吗|是什么来着|有哪些|是什么呢|是什么事情|具体是啥|能说一下吗",
                ),
                pick(
                    r,
                    "我之前还|我现在|我还|我本来|我原先|我现在还|我那时候|先前我|原先我|那我现在|我刚刚|我又|我当时|我早前",
                )
                + "有什么"
                + goal,
                pick(r, ASK_GOAL),
            )
        )
        return Lesson(start + text + end, "ask_goal", route, key)
    if roll < 0.90:
        text = r.choice(
            (
                which
                + goal
                + pick(
                    r,
                    "不做了|不算了|我不想做了|取消了|已经不算了|我取消了|已经撤销了|已经取消|我已经放弃了|先作废吧|就算了吧|我已经撤销了|不打算继续了|到此为止吧|不干了|取消掉了",
                ),
                pick(
                    r,
                    "我不再|我已经不想|我不准备|我现在不想|不打算|我不打算|我放弃|我不想再|我不想继续|我已经不再想",
                )
                + pick(
                    r,
                    "继续了|做这个了|做这件事了|干了|去做了|接着做了|继续下去了|做啦|干这事了|做了吧|动手做了|行动了",
                ),
            )
        )
        return Lesson(start + text + end, "cancel", route, key)
    if roll < 0.955:
        req = pick(
            r,
            "关于X|X这事|跟X有关|和X有关|关于X这事|和X相关|X那件事|我在X这方面|说到X|对于X|X那边|X方面|X这边|X那件事上|提到X|聊X的时候|我说的X|X那个目标|X这部分|X的事情",
        )
        noun = pick(r, NOUNS)
        text = (
            req.replace("X", noun)
            + pick(r, "的|，|，我的|的那个|，我的那个|，我原先的")
            + limit
            + pick(r, "有哪些|是什么|是啥呢|你还记得吗|是什么来着|具体是什么")
        )
        return Lesson(text + end, "ask_limit", "named", noun)
    detail = new_limit(r)
    return Lesson(detail + end, "limit", "focus", "", detail)


def train():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    seed, steps, size, rate = 741060, 1250, 30, 0.00061
    out = ROOT / "adapters" / f"{NAME}.pt"
    report = ROOT / "results" / f"train_{NAME}.json"
    if out.exists() or report.exists():
        raise FileExistsError(NAME)
    torch.manual_seed(seed)
    r = Random(seed)
    model = SituationNet.load(BASE).train()
    for part in (model.emb, model.norm, model.position, *model.local[:3], model.address):
        part.requires_grad_(False)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=rate)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=0.00007)
    stats = dict(
        seed=seed,
        steps=steps,
        batch=size,
        lr=rate,
        source={
            x: digest(ROOT / x)
            for x in (
                "situational_net.py",
                "situational_lessons.py",
                "situational_augment.py",
                "situational_contrast.py",
                "situational_joint.py",
                "situational_train.py",
                "quantity_net.py",
                "verbatim.py",
            )
        },
        parent=digest(ROOT / "adapters" / f"{BASE}.pt"),
        trainable=sum(p.numel() for p in params),
        total=sum(p.numel() for p in model.parameters()),
        train=[],
        scope="Frozen lower encoder and address matcher. Joint control and goal recall. Minibatch diagnostics only.",
    )
    begin = monotonic()
    for step in range(1, steps + 1):
        x, (a, b, p) = batch([joint(r) for _ in range(size)])
        bindings(r, size)  # Keep the same curriculum RNG replay protocol across all four phases.
        act, ref, pos = model(x)
        loss = (
            F.cross_entropy(act, a, label_smoothing=0.01)
            + F.cross_entropy(ref, b, label_smoothing=0.01)
            + 1.6 * F.cross_entropy(pos.flatten(0, 1), p.flatten())
        )
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.3, error_if_nonfinite=True)
        opt.step()
        schedule.step()
        if step == 1 or step % 250 == 0:
            line = dict(
                step=step, elapsed=round(monotonic() - begin, 2), loss=round(float(loss.detach()), 6)
            )
            print(line, flush=True)
            stats["train"].append(line)
    torch.save(dict(schema=SCHEMA, model=model.eval().state_dict()), out)
    stats["sha256"] = digest(out)
    report.write_text(json.dumps(stats, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    train()

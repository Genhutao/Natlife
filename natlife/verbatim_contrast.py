"""Contrast updates, indirect speech and literal execution on identical operands.

Train the existing reader, with neither keyword gates nor a second runtime head.
Only the speech act is different for many of the matched examples. The actual
Chinese tokens of the operand and the preceding tape state are held constant.
"""

import argparse
import json
from pathlib import Path
from random import Random
from time import monotonic

import torch
from torch.nn import functional as F

from . import clue_lessons, sprout_lessons
from .concept_train import ROOT
from .continual import digest
from .studio import OBJECTS, SCENES, SPEAKERS
from .timeline import symbols
from .verbatim import ACTS, LIMIT, encode
from .verbatim_lessons import MARKS, payload
from .verbatim_scope import ExactReader, example, pick, random_command


def contrast(r):
    """Each triple has a neutral utterance, a literal request, and one scope change."""
    while True:
        obj = r.choice(OBJECTS)
        x, y, z = r.sample(SPEAKERS, 3)
        scene = r.choice(SCENES)
        item = r.choice(
            [
                payload(r),
                clue_lessons.sample(r)[0],
                sprout_lessons.sample(r)[0],
                x + pick(r, "在|去了|刚到|回来以后去了") + scene,
                obj
                + pick(r, "目前放在|已经搬到|后来在|现在在|搁在|挪去|还放在")
                + scene
                + pick(r, "。|呢|了|！||"),
            ]
        )
        p = pick(
            r,
            "刚才|等等，|还有个地方，|我说的那条，|这儿|麻烦你|不好意思，|重新|稍微|顺便|请你|先|让我|这次|再|我想|好，||||||",
        )
        sep = pick(r, "，|：|。|: |，|！|，|，|：| |\n")
        left, right = r.choice(MARKS)
        quoted = left + item + right
        short = pick(
            r,
            "说错了|记错了|该更新啦|是我弄错了|我来修正|前面讲反了|我想起来了|提醒你|变动了|弄错了顺序|刚核实过|换个说法吧|我重新确认了|有变动|之前的作废|等下|别搞混|我说的是|我发现|不是原来那个|我补充个情况|注意|换成|答案改成|对了|多说一句|实际情况是",
        )
        verb = pick(
            r,
            "修正|更正|更新|核对|纠正|改|校对|查|记|补充|备注|说明|想|确认|调整|解释|分析|听|看|等|注意|澄清|通知|登记|整理|记录|回忆",
        )
        if r.random() < 0.60:
            short = verb + pick(
                r, "一下|下|一点|一下啊|下哦|这个|一下哈|一下吧|一下这个|一下呗|下吧|一件事|个细节|哦|||"
            )
        edit = p + short + sep + (quoted if r.random() < 0.15 else item)
        cmd = random_command(r)
        who = pick(r, "对|问|跟|告诉|私下找|发消息给|联系|回复了|在群里跟|给|曾经对")
        action = pick(
            r, "捎个口信|转告|告诉|转达给|转述给|传话给|带话给|提醒|发给|知会|通知|念给|跟|回复"
        )
        carrier = r.choice(
            [
                x + who + y + pick(r, "说|讲|道|发了一句|回了句|发消息|说了句|表示|问道|"),
                x + pick(r, "请|叫|拜托|托|让|委托|想让|要|央求|找") + y + action + z,
                x
                + pick(r, "拜托|请|托|想让|要")
                + y
                + pick(r, "给|替我给|向|帮忙给")
                + z
                + pick(r, "带个口信|捎个话|传个话|说一声|带句话|捎一句|传达消息|捎话|提个醒|说几句"),
                x
                + pick(
                    r,
                    "说|刚问|提过|刚发的消息是|在信中写道|读了一句|发了句|的台词是|他告诉我|说的是|发过来的原文是|给我的答复是",
                ),
                pick(
                    r,
                    "信里写着|纸上有句话|门口写着|他们的回答是|小孩学着说|原来的记录是|我念过|我刚刚提过|广告上写着|我转述他的意思|自主练习的要求是|老师布置的作业是|她要我复述",
                ),
            ]
        )
        reported = (
            carrier
            + pick(r, "：|：|，|:| |")
            + left
            + (cmd + "：" if r.random() < 0.18 else "")
            + item
            + right
            + pick(r, "。|，我该怎么回？|，你知道是谁说的吗？|，这是我的原话。|！|。|||")
        )
        neutral = r.choice(
            [
                edit,
                edit,
                reported,
                reported,
                reported,
                clue_lessons.sample(r)[0],
                sprout_lessons.sample(r)[0],
                p
                + pick(
                    r,
                    "怎么理解|别重复|不要复述|不要跟读|请别照念|我没让你念|我想改写|帮我翻译|该怎么回答|修改一下|替我记住|请概括|给我解释|这句话哪里错了",
                )
                + sep
                + quoted,
            ]
        )
        value = neutral
        op = pick(r, "帮我|请|给我|试试|麻烦|你|你能|那就|现在|再|只需要|你先||||") + cmd
        lft, rgt = r.choice(MARKS) if r.random() < 0.53 else ("", "")
        prefix, suffix = r.choice(
            [
                (op + pick(r, "一下|一遍|下|一句|这行字|下面这段话|这句话||") + sep + lft, rgt),
                (op + pick(r, "：|：|： |，|: |\n") + lft, rgt),
                (
                    pick(r, "把|请把|麻烦把|你将|请将|只把") + left,
                    right
                    + pick(
                        r,
                        "原样念给我|完整复述一遍|重复一遍|照样发出来|复述出来|念一遍|按原话抄一遍|照着念|再说一遍",
                    ),
                ),
                (
                    left,
                    right
                    + pick(r, "，这句话原样发给我|，上面这句照抄一次|，帮我照着念|，这段原话重复一遍"),
                ),
            ]
        )
        copy = prefix + value + suffix
        if max(len(tuple(symbols(s))) for s in (copy, neutral)) > LIMIT:
            continue
        if not neutral or not value.strip():
            continue
        seen = int(r.random() < 0.72)
        state = [int(seen and r.random() < 0.35), seen, seen, 0, 0]
        a = len(prefix)
        return (
            (neutral, state, ACTS.index("ordinary"), -1, -1),
            (copy, state, ACTS.index("span"), a, a + len(value) - 1),
            (neutral, r.choice(([0, 1, 1, 1, 0], [0, 1, 1, 0, 1])), ACTS.index("echo"), -1, -1),
        )


def examples(r):
    rows = []
    for _ in range(5):
        plain, span, echo = contrast(r)
        rows.extend((plain, span))
        if r.random() < 0.4:
            rows.append(echo)
    return rows + [example(r) for _ in range(32 - len(rows))]


def train(name="n1_exactcontrast", steps=2150, seed=135761):
    if not name.startswith("n1_exactcontrast") or not name.replace("_", "").isalnum():
        raise ValueError(name)
    path = ROOT / "adapters" / (name + ".pt")
    if path.exists():
        raise FileExistsError(path)
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    r = Random(seed)
    net = ExactReader.load("n1_exact").train()
    # Keep the character vocabulary and response decoder intact.
    for module in (net.tok, net.ack):
        module.requires_grad_(False)
    params = [p for p in net.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=0.00037, weight_decay=0.0001)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps, eta_min=0.000025)
    info = dict(
        steps=steps,
        seed=seed,
        batch=32,
        parameters=sum(x.numel() for x in params),
        parent=digest(ROOT / "adapters/n1_exact.pt"),
        source=digest(Path(__file__)),
        log=[],
    )
    start = monotonic()
    for step in range(1, steps + 1):
        xs, s, y, a, b = zip(*examples(r), strict=True)
        targets = torch.tensor(y)
        labels, positions = net(encode(xs), torch.tensor(s, dtype=torch.float32))
        mask = targets == ACTS.index("span")
        loss = F.cross_entropy(labels, targets) + 0.62 * (
            F.cross_entropy(positions[mask, :, 0], torch.tensor(a)[mask])
            + F.cross_entropy(positions[mask, :, 1], torch.tensor(b)[mask])
        )
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
        optimizer.step()
        scheduler.step()
        if step == 1 or step % 250 == 0 or step == steps:
            row = dict(
                step=step, loss=round(float(loss.detach()), 6), elapsed=round(monotonic() - start, 2)
            )
            info["log"].append(row)
            print(row, flush=True)
        if step in (500, 1000, steps):
            dst = path if step == steps else path.with_name(f"{name}_{step}.pt")
            if dst.exists():
                raise FileExistsError(dst)
            tmp = dst.with_suffix(".tmp")
            torch.save(
                dict(alphabet=net.alphabet, labels=ACTS, model=net.state_dict(), masked=True), tmp
            )
            tmp.replace(dst)
    info["sha256"] = digest(path)
    (ROOT / "results" / f"train_{name}.json").write_text(
        json.dumps(info, indent=2) + "\n", encoding="utf8"
    )
    print("finished", name, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--name", default="n1_exactcontrast")
    p.add_argument("--steps", type=int, default=2150)
    train(**vars(p.parse_args()))

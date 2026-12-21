"""Distill the *local* parent on replay while continuing matched-context training.

The frozen parent contributes only on the original generated curriculum.
All examples with new supervision, including nested quotes, receive actual
ground-truth targets. No holdout sentences or external data enter training.
"""

import argparse
import json
from copy import deepcopy
from pathlib import Path
from random import Random
from time import monotonic

import torch
from torch.nn import functional as F

from .concept_train import ROOT
from .continual import digest
from .studio import SPEAKERS
from .timeline import symbols
from .verbatim import ACTS, LIMIT, encode
from .verbatim_contrast import contrast
from .verbatim_lessons import MARKS, payload
from .verbatim_scope import ExactReader, example, pick, random_command


def paired_task(r):
    """Vary politeness, imperative position, quotation depth, and a quoted actor."""
    while True:
        plain, span, echo = contrast(r)
        val = plain[0] if r.random() < 0.43 else payload(r)
        x, y, z = r.sample(SPEAKERS, 3)
        mark, endmark = r.choice(MARKS)
        quoted = mark + val + endmark
        intro = pick(
            r,
            "麻烦你|试着|请|拜托|能不能|帮我|你能|请你|请帮我|给我|你可以|可不可以|愿意|你愿不愿意|你愿意|不妨|那就|试试|你就|能否|方便的话|咱们来|可以|能|||",
        )
        tone = pick(
            r,
            "按原话|原原本本|一字不差|一字没变地|根据原文|按我写的|照原文|不改动地|按原文|原封不动地|单独|完完整整地|只|一字不漏地|照着|再|重新|直接|原样||||",
        )
        action = pick(
            r,
            "复读|复述|照抄|重复|念|跟读|念出|读回|复制|照念|写出|说一遍|朗读|朗诵|重念|读|输出|发出|复写|抄写|说出|读出来|发回来|回传|抄|回复",
        )
        adjunct = pick(
            r,
            "一回|一下|下|一遍|一次|给我|出来|给我听|一下下|给我看看|这句|这一行|如下内容|这个词|这句话|以下文字||||||",
        )
        filler = pick(
            r,
            "测试时间，|下面有句话，|换种玩法，|小任务，|我来考你，|这回的任务是|来试一回，|请注意，|接下来听清楚，|那好，|按我说的，|我们来玩个游戏，|你准备好了吗？|给你个小练习，|我们再试试，|只做一件事，|先别答题，|别多说话，|不用你做说明，|不必多言，|你来读，|||||",
        )
        suffix = pick(
            r,
            "吗？|吗|吧|吧。|好吗|好吗？|呢？|行吗|好不好|好不？|可以吗|嘛|行不行|！|。|？|呗|呀|我想听|就好|一次|这句话|这几个词|这句|，行吗||||",
        )
        sep = pick(r, "：|，| |：|： |:|: |\n|：|：|：")
        cmd = intro + tone + action + adjunct
        optional = (mark, endmark) if r.random() < 0.37 else ("", "")
        pre, post = r.choice(
            [
                (cmd + mark, endmark + suffix),
                (cmd + mark, endmark + suffix),
                (filler + cmd + sep + optional[0], optional[1]),
                (filler + random_command(r) + sep + optional[0], optional[1]),
                (intro + pick(r, "把|将") + mark, endmark + tone + action + adjunct + suffix),
                (
                    intro
                    + pick(
                        r,
                        "只要给我原话|只要原文|原样输出这段|一字不改地回复|输出下面这行|仅抄写这一段|照读以下文字",
                    )
                    + pick(
                        r,
                        "，不作解释|，不要补充|，不需要翻译|，别再问我|，无需说明|，不加评论|，不要答题|，保持原样",
                    )
                    + sep
                    + optional[0],
                    optional[1],
                ),
            ]
        )
        pos = pre + val + post
        sentence = r.choice(
            [
                x
                + pick(r, "帮|让|想托|求|麻烦|要|试图让|要求|请|央求|叫|委托")
                + y
                + pick(
                    r, "把消息|把话|把通知|将这段话|把口信|把原话|把这个意思|把信|把这件事|把这事|把留言"
                )
                + pick(r, "转给|传递到|告知|捎给|带到|转告给|发给|转给|递给|告诉|留给|读给")
                + z
                + sep
                + quoted,
                pick(
                    r,
                    "刚刚收到的私信是|我写给别人的请求是|课本里出了道题|他的演出剧本里有句|我想知道这句话的意思|他的请求是|朋友留的作业是|我读到一行字|她竟然说|在公告栏看到",
                )
                + sep
                + mark
                + cmd
                + sep
                + val
                + endmark,
                x
                + pick(r, "让|请|曾叫|拜托|命令|竟然叫|要求|在面试的时候让")
                + y
                + tone
                + action
                + adjunct
                + quoted
                + pick(
                    r,
                    "。|，你怎么看|，他没做。|但是被拒绝了|，你觉得合适吗？|，可是他不肯。|，他同意了。",
                ),
                plain[0],
                plain[0],
            ]
        )
        if max(len(tuple(symbols(s))) for s in (sentence, pos)) <= LIMIT:
            return (pos, plain[1], ACTS.index("span"), len(pre), len(pre) + len(val) - 1), (
                sentence,
                plain[1],
                ACTS.index("ordinary"),
                -1,
                -1,
            )


def course(r):
    replay = [example(r) for _ in range(20)]
    fresh = []
    for _ in range(2):
        a, b, c = contrast(r)
        fresh.extend((a, b))
        if r.random() < 0.40:
            fresh.append(c)
    for _ in range(3):
        fresh.extend(paired_task(r))
    fresh.extend(example(r) for _ in range(12 - len(fresh)))
    return replay + fresh


def train(name="n1_exactcontrast_retain", steps=2400, seed=19617):
    if not name.startswith("n1_exactcontrast") or not name.replace("_", "").isalnum():
        raise ValueError(name)
    path = ROOT / "adapters" / (name + ".pt")
    if path.exists():
        raise FileExistsError(path)
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    r = Random(seed)
    parent = ExactReader.load("n1_exact").requires_grad_(False)
    net = deepcopy(parent).requires_grad_(True).train()
    for module in (net.tok, net.ack):
        module.requires_grad_(False)
    params = [p for p in net.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=0.00030, weight_decay=0.0002)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps, eta_min=0.00002)
    info = dict(
        steps=steps,
        seed=seed,
        batch=32,
        parameters=sum(x.numel() for x in params),
        parent=digest(ROOT / "adapters/n1_exact.pt"),
        source={
            f.name: digest(f)
            for f in (Path(__file__), ROOT / "verbatim_contrast.py", ROOT / "verbatim_scope.py")
        },
        log=[],
    )
    start = monotonic()
    for step in range(1, steps + 1):
        xs, s, y, a, b = zip(*course(r), strict=True)
        targets = torch.tensor(y)
        ids = encode(xs)
        state = torch.tensor(s, dtype=torch.float32)
        labels, positions = net(ids, state)
        with torch.no_grad():
            teacher, _ = parent(ids[:20], state[:20])
            reliable = teacher.argmax(-1) == targets[:20]
        mask = targets == ACTS.index("span")
        temp = 2.4
        fit = F.kl_div(
            (labels[:20] / temp).log_softmax(-1), (teacher / temp).softmax(-1), reduction="none"
        )
        regularizer = (fit.sum(-1) * reliable).mean() * temp**2
        loss = (
            0.27 * regularizer
            + F.cross_entropy(labels, targets)
            + 0.68
            * (
                F.cross_entropy(positions[mask, :, 0], torch.tensor(a)[mask])
                + F.cross_entropy(positions[mask, :, 1], torch.tensor(b)[mask])
            )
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
        if step in (800, 1600, steps):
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
    p.add_argument("--name", default="n1_exactcontrast_retain")
    p.add_argument("--steps", type=int, default=2400)
    train(**vars(p.parse_args()))

"""Supervise a small recurrent reader on independent events and requests.

Do not supply a chain, the referred entities, previous answers or supporting
texts with a question. Teacher labels are training targets only.
"""

import json
from hashlib import sha256
from pathlib import Path
from random import Random

import torch
from torch.nn import functional as F

from .concept_train import ROOT
from .continual import digest
from .native_binding import FIELDS, ROLES, SLOTS, SPANS
from .native_binding_lessons import annotated
from .path_binder import PATH_NAME, STEPS, PathBinder
from .reading_replay import norm
from .spoken_fit import SPOKEN, augment, draw, load_data
from .timeline import batch_text

CONTAINERS = (
    "木箱",
    "布袋",
    "盒子",
    "文件袋",
    "行李箱",
    "书包",
    "背篓",
    "铜盒",
    "提包",
    "纸箱",
    "木柜",
    "相机包",
    "快递袋",
    "包裹",
    "帆布包",
    "手袋",
    "硬壳包",
    "储物箱",
    "挎包",
    "箱子",
)
FIRST = ("parcel", "where", "heard", "intention", "scene", "preference", "choice", "meal")


def pick(r, text):
    return r.choice(text.split("|"))


def suffix(r):
    return pick(r, "|？|？|呢|呢？|啊|，还记得吗|呀|来着|，说要点就行|，简单说|，只写答案")


def relational(r, first=None):
    e = draw(r, ["XLPATJ"])
    x, l, p, a, t, j = (e[k] for k in "XLPATJ")
    thing = pick(r, f"{x}|那件{x}|我的{x}|{x}")
    people = pick(r, "的人|的那个人|的那位|的朋友|的家伙|的那一位")
    take = pick(r, "拿到|保管|接过|收下|拿走|接收|取走|得到|收着|代管|拿着")
    plan = pick(r, "打算|有意|想去|准备|考虑|计划|正打算|有兴趣去|想要|准备去")
    where = pick(
        r,
        "放在哪|位于哪里|在什么地方|现在在哪儿|搁在哪儿|在哪儿|在何处|在哪里|放在何处|在哪个地方|现在在哪",
    )
    person = pick(
        r, "人在哪里|现在在哪儿|去了哪里|人在何处|在哪个地方|位置在哪|在什么地方|这会儿在哪|此时在哪儿"
    )
    feel = pick(
        r,
        "心情怎么样|感到怎样|是什么心情|现在感觉如何|心里啥滋味|当时是什么情绪|情绪如何|状态咋样|是啥感受|心里感觉怎么样|那时的心境|当时感觉怎样|心情好不好|的情绪是什么",
    )
    first = first or r.choice(FIRST)
    curr = r.choice(("emotion", "emotion", "where"))
    subject = ""
    condition = ""
    if first == "where":
        subject = x
        target = pick(
            r,
            f"装{thing}的容器|放{thing}的袋子|收着{thing}的包|装着{thing}的箱子|用来装{thing}的东西|里面有{thing}的那个盒子|收纳{thing}的那个箱子|装{thing}的包裹",
        )
        q = pick(
            r,
            f"{target}{where}|要拿{thing}得去哪个房间找装它的东西|我得上哪儿找{target}|去哪里能取回{target}|知道{target}{where}吗|{thing}外面的容器被搁哪了",
        )
        following = ("where",)
    elif first == "meal":
        subject = t
        target = pick(
            r,
            f"我{t}吃的东西|{t}那顿吃的那样东西|我{t}吃的那道菜|{t}我吃过的东西|{t}那顿饭的食物|{t}我吃的那样食物",
        )
        if r.randrange(2):
            q = pick(r, f"{target}{where}|我得去哪儿拿{target}|{target}现在放哪儿了")
            following = ("where",)
        else:
            q = pick(r, f"{target}后来交给谁了|谁{take}了{target}|{target}现在由谁保管|{target}谁收着")
            following = ("parcel",)
    elif first in ("preference", "choice"):
        if first == "preference":
            action = pick(
                r,
                "我最喜欢的活动|我的爱好|我最爱的项目|我空闲时最喜欢做的事|我平时钟爱的事情|我的兴趣爱好|我偏爱的项目",
            )
        else:
            action = pick(
                r,
                "更省力的活动|我之前试过比较轻松的项目|不怎么累的那件事|比较省体力的活动|我体验过不费劲的项目|我觉得没那么累的活动",
            )
        target = pick(
            r,
            f"{plan}做{action}{people}|{plan}尝试{action}{people}|{plan}体验{action}{people}|{plan}参加{action}{people}",
        )
        if r.random() < 0.48:
            q = pick(r, f"{target}是谁|谁{plan}试试{action}|哪位{plan}做{action}|{action}，谁有这个打算")
            following = ("intention",)
        else:
            q = target + (feel if curr == "emotion" else person)
            following = ("intention", curr)
    else:
        if first == "parcel":
            subject = x
            target = pick(
                r,
                f"{take}了{thing}{people}|替我{take}{thing}{people}|最后{take}{thing}{people}|手上有{thing}{people}|{thing}的收件人|{thing}现在的保管者",
            )
        elif first == "heard":
            subject = x
            condition = l
            target = pick(
                r,
                f"说{thing}在{l}{people}|最先提到{thing}在{l}{people}|告诉我{thing}在{l}{people}|声称{thing}放在{l}{people}|传出{thing}在{l}这个消息{people}",
            )
        elif first == "scene":
            target = pick(
                r,
                "你扮演的人物|剧本里你的角色|这次你演的那个人|你分到的角色|故事里你演的那位|你在戏里扮的那位|我让你扮演的那个人",
            )
        else:
            subject = j
            target = pick(
                r,
                f"{plan}{j}{people}|有{j}这个计划{people}|之前说想去{j}{people}|{plan}去试试{j}{people}",
            )
        inquiry = feel if curr == "emotion" else person
        q = pick(
            r,
            f"{target}{inquiry}|{target}，{inquiry}|{target}当时{inquiry}|你还记得{target}{inquiry}吗|{target}后来{inquiry}",
        )
        following = (curr,)
    lead = pick(
        r, "|||帮我回忆下，|那|你能想起|说一下|光说结果，|请问|再想想，|不聊别的，|对了，|问你个问题，"
    )
    return (lead + q + suffix(r), ((first, subject, condition, ""),)), following


def link(r):
    e = draw(r, ["XLPATJBN"])
    x, l, p, a, t, j, b, n = (e[k] for k in "XLPATJBN")
    box = r.choice(CONTAINERS)
    sub, value = r.choice(((box, l), (a, l), (p, l), (x, box), (x, box), (x, box)))
    loc = pick(
        r,
        f"{sub}收在{value}里|我把{sub}装进{value}了|{sub}藏在{value}里|{sub}放入了{value}|我把{sub}塞进了{value}|{value}里装的是{sub}|{value}里装着{sub}|我把{sub}收进{value}里了|把{sub}放进{value}了|{sub}装到{value}里面了|{sub}被我藏进了{value}里面",
    )
    if sub == a:
        loc = pick(
            r,
            f"{a}现在人在{l}|{a}去了{l}|刚刚{a}到{l}了|{a}人在{l}呢|在{l}的是{a}|{a}待在{l}|{a}还在{l}呢|{a}在{l}等人|我看见{a}在{l}",
        )
    elif value == l:
        loc = pick(
            r,
            f"{sub}在{l}|{sub}现在放在{l}|我把{sub}从楼下拿到{l}了|{sub}的位置换到{l}了|{sub}后来放到了{l}|{sub}目前在{l}|{sub}就放在{l}里|{sub}留在了{l}|我在{l}见过{sub}|更正一下，{sub}现在在{l}",
        )
    pre = pick(r, "||||真的，|后来啊，|刚发现|顺便说，|记住，|嗯，|刚才我说错了，|更新下，")

    def fact(text, kind, key, data, condition=""):
        return (pre + text + pick(r, "||。|！|啊|呢|。"), ((kind, key, condition, data),)), ()

    k = r.randrange(12)
    if k < 5:
        return fact(loc, "where", sub, value)
    if k == 5:
        return fact(
            pick(r, f"{b}把{p}转给了{a}|{p}交到了{a}手里|{p}是{a}收下的|{a}接过了{p}"), "parcel", p, a
        )
    if k == 6:
        return fact(
            pick(r, f"我{t}吃了{p}|我吃{p}是{t}的事|{t}我点了{p}吃|{t}我吃的就是{p}"), "meal", t, p
        )
    if k == 7:
        return fact(
            pick(r, f"{a}说{x}是在{l}|{a}告诉我{x}被放在{l}了|听{a}说{x}在{l}"), "heard", x, a, l
        )
    if k == 8:
        return fact(
            pick(
                r,
                f"{a}很{n}|{a}自己说有些{n}|{a}后来感到{n}|{a}心里还挺{n}的|{a}今天有点{n}|{a}感到{n}|{a}说自己很{n}|见面时{a}很{n}",
            ),
            "emotion",
            a,
            n,
        )
    if k == 9:
        return fact(
            pick(r, f"{a}打算去{j}|{a}最近想去{j}|{a}还在犹豫要不要{j}|想去{j}的是{a}|{a}想试试{j}"),
            "intention",
            j,
            a,
        )
    if k == 10:
        return fact(
            pick(
                r,
                f"{a}拿走了{x}|我把{x}交给了{a}|{a}从{b}那里接手了{x}|{a}收下了{x}|{b}把{x}递给了{a}|{b}的{x}现在由{a}保管|{x}现在归{a}保管",
            ),
            "parcel",
            x,
            a,
        )
    return (
        pick(r, f"{a}现在人在哪儿|{a}在什么地方|你记不记得{a}去了哪里") + suffix(r),
        (("where", a, "", ""),),
    ), ()


def lesson(r, data, step, seed):
    batch = [relational(r) for _ in range(16)] + [link(r) for _ in range(12)]
    ordinary = augment(data, r, step, seed)
    # Replay a mix of original fields, explicit exclusions and two-fact statements.
    for src in (ordinary[:10], ordinary[10:16], ordinary[16:]):
        for pair in r.sample(src, 4):
            batch.append((r.choice(pair), ()))
    return batch


def train(steps=5200, seed=692344):
    r = Random(seed)
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    dst = ROOT / "adapters" / (PATH_NAME + ".pt")
    report = ROOT / "results" / ("train_" + PATH_NAME + ".json")
    if dst.exists() or report.exists():
        raise FileExistsError(dst)
    parent = ROOT / "adapters" / (SPOKEN + ".pt")
    source = torch.load(parent, map_location="cpu", weights_only=True)
    seen = set(source["examples"])
    if sha256("".join(sorted(seen)).encode()).hexdigest() != source["meta"]["ledger"]:
        raise ValueError("ledger changed")
    for name, value in source["meta"]["sources"].items():
        if digest(ROOT / name) != value:
            raise ValueError("changed " + name)
    net = PathBinder()
    res = net.load_state_dict(source["model"], strict=False)
    extra = set(res.missing_keys)
    if (
        res.unexpected_keys
        or not extra
        or any(k.split(".")[0] not in ("transition", "choose", "initial", "input") for k in extra)
    ):
        raise ValueError(res)
    old = [p for k, p in net.named_parameters() if k not in extra]
    new = [p for k, p in net.named_parameters() if k in extra]
    opt = torch.optim.AdamW(
        [dict(params=old, lr=0.00046), dict(params=new, lr=0.0023)], weight_decay=0.007, foreach=False
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=0.00003)
    data = load_data()
    log = []
    exact = many = correct = count = 0
    for step in range(1, steps + 1):
        examples = lesson(r, data, step, seed)
        texts, y = zip(*(annotated(row) for row, _ in examples), strict=True)
        seen.update(sha256(norm(t).encode()).hexdigest() for t in texts)
        gold = torch.tensor(y)
        future = torch.tensor(
            [[FIELDS.index(f) for f in path] + [0] * (STEPS - len(path)) for _, path in examples]
        )
        ids = batch_text(texts)[0]
        if ids.size(1) > 96:
            raise ValueError("context")
        ids.masked_fill_((torch.rand(ids.shape) < 0.026) & (ids >= 8), 3)
        mode, fields, span, path = net(ids)
        loss = F.cross_entropy(mode, gold[:, 0]) + F.cross_entropy(
            fields.flatten(0, 1), gold[:, 1:3].flatten()
        )
        local = F.cross_entropy(span.flatten(0, 1), gold[:, 3:].flatten(), reduction="none")
        weight = 1 + gold[:, 3:].flatten().ne(0).float() * 2
        loss += 3.3 * (weight * local).sum() / weight.sum()
        loss += 1.5 * F.cross_entropy(path.flatten(0, 1), future.flatten())
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1, error_if_nonfinite=True)
        opt.step()
        sched.step()
        with torch.no_grad():
            guess = torch.cat((mode.argmax(1)[:, None], fields.argmax(2), span.argmax(2)), dim=1)
            ok = (guess == gold).all(1) & path.argmax(-1).eq(future).all(1)
            exact += int(ok.sum())
            count += len(ok)
            many += len(ok[:16])
            correct += int(ok[:16].sum())
        if step % 200 == 0 or step == steps:
            log.append(
                dict(
                    step=step,
                    n=count,
                    exact=exact,
                    compound=many,
                    compound_exact=correct,
                    loss=round(loss.item(), 6),
                )
            )
            print(log[-1], flush=True)
            exact = many = correct = count = 0
    info = dict(
        name=PATH_NAME,
        seed=seed,
        steps=steps,
        seen=len(seen),
        ledger=sha256("".join(sorted(seen)).encode()).hexdigest(),
        trainable=sum(p.numel() for p in net.parameters()),
        new=sum(p.numel() for p in new),
        parent=digest(parent),
        log=log,
        sources={
            **source["meta"]["sources"],
            "path_binder.py": digest(ROOT / "path_binder.py"),
            Path(__file__).name: digest(Path(__file__)),
        },
    )
    with dst.open("xb") as f:
        torch.save(
            dict(
                meta=info,
                model=net.state_dict(),
                examples=sorted(seen),
                layout=(ROLES, FIELDS, SLOTS, SPANS, STEPS),
            ),
            f,
        )
    report.write_text(json.dumps(dict(info, sha256=digest(dst)), indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    train()

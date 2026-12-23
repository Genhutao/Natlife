"""Teach first/second person reversal, quotation, and free topic handoff."""

import json
import random
from pathlib import Path

import torch
from torch.nn import functional as F

from .concept_train import ROOT
from .continual import digest
from .invitation import Invitation
from .invitation_fit import draw
from .invitation_roles import VERSION, group
from .invitation_turn import NAME, TURNS, Speakers
from .reverie import encode


def extra(r):
    def p(text):
        return r.choice(text.split("|"))

    pre = p(
        "||对啦，|还有啊|嗯。|话说|其实|唔，|等一下，|嗯嗯，|我还没讲完，|等等，|换我了，|那好，|那个|顺便说下，"
    )
    suf = p("||。|呀|啊|哦|呢|的|！|行吗|可以嘛|喵~|...|。你有空吗")
    verb = p("说|聊|讲|讲讲|说说|分享|谈|聊聊")
    prep = p("跟|和|同|对|向")
    end = p("点话|点东西|件事|些事|点事|点什么|些话|点心事|个事|件事情|个秘密|几句|两句|几句话")
    want = p("要|想|想要|还想|想再|打算|希望能|其实想|有点想")
    take = p(
        "我有话想跟你说|我想跟你说说话|有个事我想告诉你|想跟你说件事|我有事情告诉你|我想给你讲个东西|我有点心事想说|我也想开口了|我这里有几句话|我有几句话说|我有话要讲|我能说几句吗|听我说件事|我有话对你说|我讲个事给你听|我想聊点事|我想说会儿话|有件事想向你倾诉"
    )
    a = "我" + want + prep + "你" + verb + end
    b = "你" + want + prep + "我" + verb + end + "吗"
    other = "他" + want + prep + "我" + verb + end
    quote = (
        p(
            "请你翻译|换句话说|你刚才说|她说|复述|你听见的原话是|照着念|别人发了句|小马刚才和我说|如果她说"
        )
        + "「"
        + r.choice((a, b, take))
        + "」"
    )
    independent = p(
        "你想说啥就说|你有什么想讲的就讲|说你想说的话|你来说说自己的想法吧|讲几句你想讲的|你自己想说什么就说什么|你随便开口吧|你也讲点你的|说你自己想说的|来点你想说的话|我听你说，想说啥都行|你想说的都可以告诉我|你想分享什么都行|你来说说|我想听你讲点什么|你来随便聊两句|你有想说的就说出来|有想说的尽管说吧|开个话题你来定"
    )
    wrong = p(
        "我不是要跟你说话|我不知道怎么跟你说|我想听你说什么来着|我要对他说什么才好|我想告诉你我今天很伤心|我有什么话跟你说吗|你有没有听我说话|我能不能跟你讲道理|你猜我想说什么|你想要我讲什么|我刚才说什么|是不是我想太多了|我不打算说了|你还记得我跟你说的话吗|我没有什么要说的|我有没有告诉你我是谁|我想听你说为什么喜欢我|我觉得好难|我想一个人静静|她不想说话|我想告诉你我去过海边|你打算怎么跟我解释|你对今天的事有何感想|我想问你几个问题|我想问你件事"
    )
    return [
        (pre + s + suf, k)
        for s, k in (
            (a, "take"),
            ("我" + want + verb + end, "take"),
            (take, "take"),
            (b, "invite"),
            (other, "reported"),
            (quote, "reported"),
            (independent, "invite"),
            (wrong, "ask_other"),
        )
    ]


def train(steps=2600, seed=88214):
    dst = ROOT / "adapters" / (NAME + ".pt")
    report = ROOT / "results" / ("train_" + NAME + ".json")
    if dst.exists() or report.exists():
        raise FileExistsError(dst)
    rng = random.Random(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(2)
    base = Invitation.load(VERSION)
    m = Speakers()
    with torch.no_grad():
        for name, param in m.named_parameters():
            v = base.state_dict()[name]
            param[: len(v)].copy_(v)
    course = dict(draw(rng) for _ in range(26000))
    for i in range(2500):
        course.update(group(rng))
    for i in range(3500):
        course.update(extra(rng))
    pairs = list(course.items())
    rng.shuffle(pairs)
    x = encode([k for k, a in pairs])
    y = torch.tensor([TURNS.index(a) for k, a in pairs])
    opt = torch.optim.AdamW(m.parameters(), lr=0.0018)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=0.0001)
    scores = []
    for i in range(1, steps + 1):
        idx = torch.randint(2048, len(x), (92,))
        logits = m(x[idx])
        loss = F.cross_entropy(logits, y[idx])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        if i % 260 == 0:
            with torch.no_grad():
                k = m.eval()(x[:2048]).argmax(1)
                scores.append(int((k == y[:2048]).sum()))
                m.train()
            print(i, len(x), scores[-1], flush=True)
    with dst.open("xb") as f:
        torch.save(dict(acts=TURNS, model=m.state_dict()), f)
    report.write_text(
        json.dumps(
            dict(
                steps=steps,
                seed=seed,
                train=len(x) - 2048,
                valid=2048,
                scores=scores,
                source=digest(Path(__file__)),
                parent=digest(ROOT / "adapters" / (VERSION + ".pt")),
                model=digest(ROOT / "invitation_turn.py"),
                sha256=digest(dst),
                parameters=sum(p.numel() for p in m.parameters()),
            ),
            indent=2,
        )
        + "\n",
        encoding="utf8",
    )


if __name__ == "__main__":
    train()

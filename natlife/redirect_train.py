"""Contrast corrected targets, indirect speech, emotional performance and speaker roles."""

import json
import time
from pathlib import Path
from random import Random

import torch
from torch.nn import functional as F

from .concept_train import ROOT
from .continual import digest
from .framing import FORMS, REFERENTS, Framing
from .framing_train import HINT, PREFIX, PUNCT, TARGETS
from .framing_train import lesson as earlier
from .timeline import batch_text

DEST = {
    **TARGETS,
    "company": "陪我说会话|你愿意跟我聊几句吗|能陪我聊聊吗|陪我聊会天好不好|能不能在这里陪着我|陪我一会|来陪我坐一会儿|陪我聊几句|陪伴我|让我跟你聊两句|做我的聊天伙伴|陪我说说话吧|陪陪我|我们能不能聊两句|想找你聊会天|可以做我的情感伙伴吗|陪我聊一会好吗",
    "affection": "你爱我不|你喜欢不喜欢我|你喜欢我么|你会不会喜欢我|对我是什么感觉|你喜欢我嘛|你爱我吗|爱不爱我|喜不喜欢我",
    "food": "你喜欢吃点什么|你口味怎么样|你想吃什么|你爱吃啥|你一般想吃的东西|你吃什么|你想尝什么|吃的|你爱吃的菜|你最爱吃啥",
    "ability": "你会啥|你能做些什么|你可以干嘛|你会些什么|你会什么|你能干什么|你有什么特长|你有什么本领|你可以帮到我什么|你究竟会干嘛",
    "interests": "你喜欢干啥|你喜欢做啥|你喜欢干什么事情|你平常喜欢玩啥|你有什么爱好|你的兴趣|你喜欢玩什么|你喜欢做的事|你平时一般爱干嘛|你有空会做什么",
    "about": "你叫什么|你是谁|你是哪一位|你叫啥啊|你叫什么名字",
    "drink": "你喜欢喝哪种饮料|你爱喝什么|你的饮料口味|你想喝什么",
    "food_memory": "我喜欢吃什么|我最爱吃啥|我爱吃的东西|你还记得我喜欢吃什么吗",
    "understand": "你听懂我的意思了没|你能明白我的话么|你理解我吗|你能理解我的话嘛",
    "clarify": "刚才你表演的什么|你在演啥呀|刚才你装的什么|你是在演什么|你演的是哪种情绪|你刚刚演的是什么感觉|刚刚你想表达什么|你想说什么|上面那段话是什么意思|能解释下你刚才的意思吗|你刚才是啥意思|你这话什么意思啊|你说什么呢|我怎么没听明白",
}


def lesson(r):
    if r.random() < 0.56:
        return earlier(r)

    def pick(s):
        return r.choice(s.split("|"))

    head = pick(PREFIX)
    tail = pick(HINT) + pick(PUNCT)
    name = r.choice((*DEST, "company", "company", "interests", "ability", "clarify", "about"))
    text = pick(DEST[name])
    form = "explain" if name == "clarify" else "plain"
    p = r.random()
    if p < 0.48:
        other = r.choice([t for t in DEST if t != name])
        before = (
            pick(DEST[other])
            if r.random() < 0.68
            else pick(
                "你对我的态度|喜欢不喜欢我|吃的东西|吃饭|前面那件事|你是谁|他要什么|你叫什么|她的事|那些|那个|你喜不喜欢|你要做什么|这个|这个问题"
            )
        )
        text = (
            pick(
                "我问的不是|我没问|我不是在问|谁问你|我不是想知道|先不说|不是说|没让你讲|不说|别再讲|别回答|不要说|不是问|不用讲"
            )
            + before
            + pick("，|。| |！||")
            + pick(
                "我问的是|想问下|我是说|我要知道的是|我是问|我想知道|换个问题，|想知道|我说的是|直接回答|我问|我只是想问|我要问的是|我的意思是|而是|我是想问|你说说看"
            )
            + text
        )
    elif p < 0.63:
        first = pick(
            "朋友问我|小明问|有人说|他说|我同事问|他问我|她问|男主说|她刚才说|我姐姐在问|他们想知道|他一直问|昨天有人问|小姑娘说"
        )
        text = first + pick("，|“|：|「||") + text + pick("”|」|这句话||")
        form = "quoted"
        name = "pass"
    elif p < 0.83:
        text = (
            pick(
                "我问你|我刚才想知道|其实我就是想问问|我问的是|我说的就是|小猫，|小猫咪|骑士，|其实我好奇|我很好奇|我只是想问|所以你说|那你说说|就问你|你说|快回答我|我是想问|我是说|老实说|别跑题，|所以呢，"
            )
            + text
        )
    elif name == "company":
        text = (
            pick("你可以|可以|能不能|能否|你能|可不可以|麻烦|你可不可以|能|愿不愿意|愿意|想请你|想要你")
            + "陪"
            + pick("着我|我")
            + pick(
                "聊一会儿|说两句话|随便聊聊|聊一下|说句话|闲聊|坐一下|聊几句|聊会天|说会儿话|谈谈心|聊一小会儿|待会儿"
            )
        )
    return head + text + tail, name, "explicit", form


def train(
    steps=4400,
    *,
    seed=712488,
    sample=lesson,
    parent="n1_framing",
    name="n1_redirect",
    initial=None,
    source=__file__,
    rate=0.00018,
):
    torch.set_num_threads(2)
    torch.manual_seed(seed)
    rng = Random(seed)
    net = (Framing.load(parent) if initial is None else initial()).train()
    labels = (net.subjects, REFERENTS, FORMS)
    opt = torch.optim.AdamW(net.parameters(), lr=rate)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, 0.000023)
    stats = dict(
        seed=seed,
        steps=steps,
        batch=36,
        parent=digest(ROOT / f"adapters/{parent}.pt"),
        source=digest(Path(source)),
        trainer=digest(Path(__file__)),
        log=[],
    )
    start = time.monotonic()
    for i in range(1, steps + 1):
        batch = [sample(rng) for _ in range(36)]
        x, l = batch_text([v[0] for v in batch])
        x.masked_fill_((torch.rand(x.shape) < 0.013) & (x >= 8), 3)
        a, b, c, aux = net(x, l)
        gold = [torch.tensor([vocab.index(s[k]) for s in batch]) for k, vocab in enumerate(labels, 1)]
        loss = 0.002 * aux + sum(
            w * F.cross_entropy(item, y, label_smoothing=0.016)
            for item, y, w in zip((a, b, c), gold, (1.0, 0.65, 0.79), strict=True)
        )
        opt.zero_grad(set_to_none=True)
        loss.backward()
        if i == 1:
            stats["connected"] = sum(p.numel() for p in net.parameters() if p.grad is not None)
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        sch.step()
        if i in (1, steps) or i % 400 == 0:
            row = dict(step=i, loss=round(loss.item(), 6), seconds=round(time.monotonic() - start, 1))
            print(row, flush=True)
            stats["log"].append(row)
    path = ROOT / f"adapters/{name}.pt"
    torch.save(dict(model=net.state_dict(), labels=labels), path)
    stats.update(sha256=digest(path))
    (ROOT / f"results/train_{name}.json").write_text(json.dumps(stats, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    train()

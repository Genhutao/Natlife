"""Learn the difference between a question still being dictated and a request for a comparison now."""

import json
from hashlib import sha256
from pathlib import Path
from random import Random

import torch
from torch.nn import functional as F

from .affective_situations_fit import scenes
from .affective_turns import MOODS
from .concept_train import ROOT
from .continual import digest
from .floor_observation import lesson as retain
from .resumption_train import contrast
from .timeline import batch_text
from .turntaking import load_floor
from .turntaking_phrases import examples

NAME = "n1_resumption_boundaries"


def sample(r):
    def pick(words):
        return r.choice(words.split("|"))

    n = r.randrange(10)
    if n < 3:
        t = pick("刚刚|最早|之前|眼下|刚才|先前|原来|现在|这会儿|一开始|后来|当时||")
        who = pick("他|我|你|她|我|我自己|小雨|对方|那个人|我俩")
        f = pick("感受|心境|情绪|心情|感觉")
        head = pick("你说|猜猜|你觉得|那|问一下|你看|我想知道|你想想看|说起来|所以|||")
        q = pick(
            f"{t}{who}是什么{f}|{who}{t}的{f}是什么|{who}的{f}如何|{who}{t}啥{f}|{who}{t}怎么样|{who}{t}是啥{f}|{who}叫什么|{who}的名字是啥|{who}有啥想法|{who}是怎么了"
        )
        return head + q + pick("？||呢|吗|啊|？|来着|呀|的"), "ordinary"
    if n < 5:
        s, label = scenes(r)
        return s[0], label
    if n < 7:
        f = pick(r.choice(list(MOODS.values())))
        return pick(
            f"我刚才{f}，现在也{f}|他问我是不是{f}|我现在{f}|是这样的，我{f}。|当时我{f}，身边的人都在帮忙|还好他们帮我了，真是{f}|我不想再感到{f}了|我是因为考砸了才{f}的"
        ), "ordinary"
    gap = pick("。|，|……|？|，那|，还有|，对了，")
    a = pick(
        "刚开始我是什么感受|刚才他们都怎么样|刚才我怎么说的|那时我是什么心情|我当时有什么感觉|最初那会儿什么感受|我先前有啥心事|后来有什么不一样|刚刚那人什么情绪|前面我怎么想的"
    )
    b = pick(
        "帮我讲一下|你能不能分析|你比较下|你能描述一下|请你讲讲|帮我总结|你能说一下|你来谈谈|能不能讲讲|你说说|你比较一下|请分析一下|你能帮我理一理"
    )
    c = pick("这几次|先后|整个过程|前后|从开头到现在|两次|整件事里")
    detail = pick("心情变化|的变化|情绪的转变|有什么变化|感受的改变|情绪的差别|的不同|区别在哪里")
    direct = a + gap + b + c + detail + pick("吗|吧|吗？|么|好不好|呀|？")
    if n < 9:
        return direct, "interrupt"
    return pick(
        f"他问我：‘{direct}’|将来我才会请你帮忙，{direct}是后面的问题|纸上写着‘{direct}’|这句‘{direct}’是台词|他问了她一句‘{direct}’"
    ), "ordinary"


def train(steps=925, seed=853401):
    torch.set_num_threads(1)
    path = ROOT / "adapters" / (NAME + ".pt")
    if path.exists():
        raise FileExistsError(path)
    r = Random(seed)
    torch.manual_seed(seed)
    net = load_floor("n1_resumption")
    net.encoder.train()
    prior = load_floor("n1_resumption")
    opt = torch.optim.AdamW(net.encoder.parameters(), lr=0.000081)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=0.000009)
    logs = []
    lines = list(examples(False))
    seen = set()
    for step in range(1, steps + 1):
        rows = (
            [sample(r) for _ in range(16)]
            + [contrast(r) for _ in range(19)]
            + [retain(r) for _ in range(7)]
            + [r.choice(lines) for _ in range(6)]
        )
        seen.update(sha256(s.encode()).digest() for s, _ in rows)
        ids, l = batch_text([s for s, _ in rows])
        y = torch.tensor([net.cues.index(v) for _, v in rows])
        with torch.no_grad():
            p = prior.encoder(ids, l)[0]
        logits, _, aux = net.encoder(ids, l)
        align = (p.argmax(-1) == y).float() * F.kl_div(
            (logits / 1.75).log_softmax(-1), (p / 1.75).softmax(-1), reduction="none"
        ).sum(-1)
        loss = F.cross_entropy(logits, y, label_smoothing=0.012) + 1.2 * align.mean() + 0.003 * aux
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.encoder.parameters(), 1, error_if_nonfinite=True)
        opt.step()
        sched.step()
        if step % 200 == 0 or step == steps:
            logs.append(dict(step=step, loss=round(float(loss.detach()), 5), distinct=len(seen)))
            print(logs[-1], flush=True)
    meta = dict(
        name=NAME,
        seed=seed,
        steps=steps,
        parent=digest(ROOT / "adapters/n1_resumption.pt"),
        ledger=sha256(b"".join(sorted(seen))).hexdigest(),
        sources={
            p.name: digest(p)
            for p in (
                Path(__file__),
                ROOT / "affective_situations_fit.py",
                ROOT / "resumption_train.py",
                ROOT / "floor_observation.py",
            )
        },
        log=logs,
    )
    with path.open("xb") as f:
        torch.save(dict(meta=meta, cues=net.cues, actions=net.actions, model=net.state_dict()), f)
    (ROOT / "results" / ("train_" + NAME + ".json")).write_text(
        json.dumps(dict(meta, sha256=digest(path)), indent=2) + "\n", encoding="utf8"
    )


if __name__ == "__main__":
    train()

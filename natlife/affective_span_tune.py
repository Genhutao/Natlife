"""Boundary and time contrasts, with independently sampled unseen name characters."""

import json
from hashlib import sha256
from pathlib import Path
from random import Random

import torch
from torch.nn import functional as F

from .affective_delta import BASE, NAME, REQUEST, DeltaReader
from .affective_memory import LABELS
from .affective_turns import MOODS, lesson
from .concept_train import ROOT
from .continual import digest
from .neural_dialogue import restore
from .timeline import batch_text

NEXT = NAME + "_spans"


def augmented(r):
    def pick(s):
        return r.choice(s.split("|"))

    name = "".join(chr(r.randrange(0x4E00, 0x9F00)) for _ in range(r.choice((2, 2, 2, 3, 3, 4))))
    pre = pick(
        "||那|还有，|请问|你觉得|其实|所以|你能告诉我|咱俩对比一下，|从前面的话里，|麻烦你|等一会儿，|我想知道，|回过头想想，|再说说|你判断一下，"
    )
    post = pick("||呀|呢|吧|啊|好不好|？|嘛|。|，简单说说|，只说结论|呗|了吗|？")
    if r.random() < 0.54:
        q, a, b, ask, task, ref = lesson(r)
        if ref and r.random() < 0.87:
            return q.replace(ref, name), a, b, ask, task, name
        return q, a, b, ask, task, ref
    count = r.randrange(10)
    if count < 4:
        a, b = r.sample(list(MOODS), 2)
        x, y = pick(MOODS[a]), pick(MOODS[b])
        first = pick(
            f"{name}说|{name}后来告诉我|{name}说他|{name}说她|{name}说自己|我听{name}说自己|{name}的心情是|{name}现在"
        )
        part = first + pick("||很|非常|感觉|觉得|其实很|似乎挺|挺|有点|真的有些") + x
        mine = (
            pick("我|可我|而我|至于我|我自己|但我")
            + pick("是|倒是|现在很|其实|现在是|还是|挺|真的有点|可就|觉得很")
            + y
        )
        q = pick(f"{part}，{mine}|{mine}。{part}|{part}，{mine}")
        return pre + q + post, b, a, "plain", "report", name
    if count < 8:
        peer = r.randrange(2)
        who = pick(f"他|她|{name}|{name}|{name}|对方|{name}") if peer else "我"
        ref = name if who == name else ""
        past = r.randrange(2)
        t = (
            pick("更正前|最初|改口之前|开头|开始时|原先|先前|之前|最早|刚开始|前一次")
            if past
            else pick("现在|眼下|这会儿|此刻|刚刚|目前||眼下|现在")
        )
        feeling = pick("感受|心情|情绪|感觉|心境")
        pred = pick("如何|呢|怎样|是什么|怎么样|啥样|是哪种|是怎样的|怎么形容|是什么样的")
        q = pick(
            f"{t}{who}的{feeling}{pred}|{who}{t}的{feeling}{pred}|那{who}{t}{feeling}{pred}|{who}在{t}是什么{feeling}|{t}{who}是什么{feeling}|只说{who}{t}的{feeling}|只讲讲{t}{who}的{feeling}|单看{who}的{feeling}，{t}{pred}"
        )
        intent = ("prior_" if past else "present_") + ("peer" if peer else "self")
        return (
            pre + q + post,
            "keep",
            "keep",
            "plain" if past else ("ask_other" if peer else "ask_self"),
            intent,
            ref,
        )
    feeling = pick("情绪|心情|感觉|感受|心态")
    compare = pick("跟之前比|前后对照|和前面相比|对照开头|前后||刚刚|这几句话里|到现在")
    a = pick("谁|谁的|哪一个人的|哪个人的|我们两人谁的|我和他谁的|咱俩谁的|两个人中谁的|我俩谁的")
    b = pick(
        "变过|不同了|变化过|变了|有变化|出现了变化|改了|不太一样了|发生了改变|不一样|改变了|前后有变"
    )
    return pre + compare + a + feeling + b + post, "keep", "keep", "plain", "delta", ""


def fit(name=NEXT, seed=552371, steps=2200):
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    r = Random(seed)
    path = ROOT / "adapters" / (name + ".pt")
    if path.exists():
        raise FileExistsError(path)
    current = restore(NAME)
    model = DeltaReader.trainable()
    model.load_state_dict(current["model"])
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=0.00049, weight_decay=0.002, foreach=False)
    decay = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=0.00007)
    log = []
    records = set()
    n = correct = 0
    for i in range(1, steps + 1):
        lines = []
        targets = []
        while len(lines) < 32:
            q, a, b, m, intent, ref = augmented(r)
            if not q or len(q) > 94:
                continue
            records.add(sha256(q.encode()).digest())
            s = q.index(ref) + 1 if ref else 0
            e = s + len(ref) - 1 if s else 0
            lines.append(q)
            targets.append(
                [l.index(x) for l, x in zip((*LABELS, REQUEST), (a, b, m, intent), strict=True)] + [s, e]
            )
        gold = torch.tensor(targets).T
        pred = model.features(batch_text(lines)[0])
        loss = sum(
            w * F.cross_entropy(x, y)
            for w, x, y in zip((1, 1, 0.8, 1.5, 1.1, 1.1), pred, gold, strict=True)
        )
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1, error_if_nonfinite=True)
        opt.step()
        decay.step()
        correct += int((torch.stack([x.argmax(1) for x in pred]) == gold).all(0).sum())
        n += len(lines)
        if i % 200 == 0 or i == steps:
            log.append(dict(step=i, n=n, correct=correct, loss=round(float(loss.detach()), 6)))
            print(log[-1], flush=True)
            n = correct = 0
    meta = dict(
        name=name,
        parent=BASE,
        updated_from=digest(ROOT / "adapters" / (NAME + ".pt")),
        seed=seed,
        steps=steps,
        labels=REQUEST,
        sources={
            p.name: digest(p)
            for p in (Path(__file__), ROOT / "affective_turns.py", ROOT / "affective_delta.py")
        },
        log=log,
        distinct=len(records),
        ledger=sha256(b"".join(sorted(records))).hexdigest(),
    )
    with path.open("xb") as f:
        torch.save(dict(model=model.state_dict(), meta=meta), f)
    (ROOT / "results" / ("train_" + name + ".json")).write_text(
        json.dumps(dict(meta, sha256=digest(path)), indent=2) + "\n", encoding="utf8"
    )


if __name__ == "__main__":
    fit()

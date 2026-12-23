"""Transfer emotion updates and speaking rights on held and ordinary turns.

Past experiences and fictional speakers are not evidence of present mood.
After a request to wait, an ordinary event can still update a feeling. A
new direct question shifts the floor, but a quote of that question does not.
"""

import json
from hashlib import sha256
from pathlib import Path
from random import Random

import torch
from torch.nn import functional as F

from .affective_delta import BASE, REQUEST, DeltaReader
from .affective_indirect_fit import NAME, pair, queries
from .affective_memory import LABELS
from .affective_span_tune import augmented
from .affective_turns import MISS, MOODS, PRESSURE
from .concept_train import ROOT
from .continual import digest
from .floor_observation import lesson as retain
from .neural_dialogue import restore
from .resumption_train import contrast
from .timeline import batch_text
from .turntaking import load_floor
from .turntaking_phrases import examples

TEMPORAL = "n1_affective_temporal_situations"
FLOOR = "n1_resumption_discourse"


def scenes(r):
    def pick(words):
        return r.choice(words.split("|"))

    occasion = r.choice(PRESSURE)
    mishap = r.choice(MISS)
    prefix = pick(
        "现在|我这下|这会儿|我终于|还好|说着说着|我现在|接下来|我一下子|刚才|我心里|总算|目前||"
    )
    fixed = pick(
        "有位好心人帮忙了|找到备用的了|东西找回来了|有人带了多余的|还有另一份|碰见了一个熟人|有人来接了|多亏有人帮我|朋友来搭把手了|同事帮忙解决了|老师帮我解了围|同学有多的|赶上了末班车|他想了个办法|还有时间|学姐已经搞定了|师傅帮我修好了|室友递给了我一份|错过了还有下一班|有搭档在身边"
    )
    reaction = r.choice(("relieved", "nervous", "relieved", "nervous", "worried", r.choice(list(MOODS))))
    word = pick(MOODS[reaction])
    first = pick(
        f"{occasion}快开始了|要{occasion}了|马上{occasion}了|还差两分钟就得{occasion}了|眼看就要{occasion}|{occasion}已经开始|轮到我的时候|明天就要{occasion}了"
    )
    start = (
        pick(f"{first}，{mishap}|{mishap}，{first}|{first}，可是{mishap}|{first}，结果{mishap}")
        if reaction in ("nervous", "worried")
        else fixed
        if reaction == "relieved"
        else pick("今天发生了一件事|刚走出家门|有个朋友来找我|一早收到了消息|收到结果之后|现在说起来")
    )
    stop = pick("。|！||啊。|……|。|了。")
    tail = pick("先不用接话。|你先听我讲。|后面还有呢。|还没讲完。|继续听我说。")
    k = r.randrange(10)
    if k < 7:
        x = prefix + word
        q = (
            pick(
                f"{x}，{start}|{start}，{x}|{start}，我{word}|{x}。{start}|{start}，我刚才还{word}呢|{x}，因为{start}"
            )
            + stop
        )
        return (q, reaction, "keep", "plain", "report", ""), "ordinary"
    if k == 7:
        q = pick(
            f"假如我{word}，你会怎么做|书里写道：{prefix}{word}|你能演一段{word}的戏吗|他问我今天{word}不{word}|用{word}这个词造个句子|{word}这个词的意思是什么|万一我突然{word}呢"
        )
        return (q + stop, "keep", "keep", "plain", "base", ""), "ordinary"
    q = pick(
        "原来和现在我是什么感觉|说说情绪的变化|我的心情有什么转变|换成你的话能讲讲情绪有什么不同吗|从头到尾心情怎么变的|说说我前后的心境|比较一下两次的感受|你来描述一下感受有什么转变|先前的感受是什么，现在又变成了什么|如何形容心态的变化"
    )
    t = pick(
        "我刚才说了什么感受|我现在怎么样了|我当时的感受是什么|说一下我最早的情绪|我当时是啥状况|之前是怎么想的|你听明白了吗|还有一个问题|请你帮我分析下"
    )
    q = pick(f"{t}，{q}|{q}|{t}？{q}") + pick("？|呢|吗|呀|好不好|么")
    if k == 9:
        return (q, "keep", "keep", "plain", "delta", ""), "interrupt"
    quote = pick(
        f"我问他：‘{q}’|她说‘{q}’|我当时心里想的是‘{q}’|我写了个问题：{q}|{q}{tail}|先不用回答。{q}{tail}"
    )
    return (quote, "keep", "keep", "plain", "base", ""), ("hold" if tail in quote else "ordinary")


def train(temporal, steps, seed):
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    r = Random(seed)
    parent, name = (NAME, TEMPORAL) if temporal else ("n1_resumption", FLOOR)
    path = ROOT / "adapters" / (name + ".pt")
    if path.exists():
        raise FileExistsError(path)
    if temporal:
        net = DeltaReader.trainable()
        net.load_state_dict(restore(parent)["model"])
        net.train()
        parameters = list(net.parameters())
    else:
        net = load_floor(parent)
        net.encoder.train()
        parameters = list(net.encoder.parameters())
        teacher = load_floor(parent)
        lines = list(examples(False))
    rate = 0.00021 if temporal else 0.000107
    opt = torch.optim.AdamW(parameters, lr=rate, weight_decay=0.006, foreach=False)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=rate / 7)
    log = []
    seen = set()
    for i in range(1, steps + 1):
        situations = [scenes(r) for _ in range(11)]
        if temporal:
            batch = [s for s, _ in situations]
            batch += (
                [x for _ in range(2) for x in pair(r)]
                + [queries(r) for _ in range(3)]
                + [augmented(r) for _ in range(14)]
            )
            texts = [x[0] for x in batch]
            gold = []
            for q, a, b, m, g, ref in batch:
                s = q.index(ref) + 1 if ref else 0
                e = s + len(ref) - 1 if s else 0
                gold.append(
                    [l.index(x) for l, x in zip((*LABELS, REQUEST), (a, b, m, g), strict=True)] + [s, e]
                )
            y = torch.tensor(gold).T
            pred = net.features(batch_text(texts)[0])
            loss = sum(
                w * F.cross_entropy(p, t)
                for w, p, t in zip((1, 1, 0.8, 1.5, 1.2, 1.2), pred, y, strict=True)
            )
        else:
            batch = [(s[0], label) for s, label in situations]
            batch += [(queries(r)[0], "interrupt") for _ in range(4)]
            batch += (
                [contrast(r) for _ in range(15)]
                + [retain(r) for _ in range(10)]
                + [r.choice(lines) for _ in range(8)]
            )
            texts = [x[0] for x in batch]
            y = torch.tensor([net.cues.index(v) for _, v in batch])
            ids, lengths = batch_text(texts)
            with torch.no_grad():
                prev = teacher.encoder(ids, lengths)[0]
            scores, _, aux = net.encoder(ids, lengths)
            prior = F.kl_div(
                (scores / 1.8).log_softmax(-1), (prev / 1.8).softmax(-1), reduction="none"
            ).sum(-1)
            loss = (
                F.cross_entropy(scores, y, label_smoothing=0.009)
                + 0.72 * (prior * (prev.argmax(-1) == y)).mean()
                + 0.003 * aux
            )
        seen.update(sha256(t.encode()).digest() for t in texts)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(parameters, 1, error_if_nonfinite=True)
        opt.step()
        schedule.step()
        if i % 200 == 0 or i == steps:
            log.append(dict(step=i, loss=round(float(loss.detach()), 5), distinct=len(seen)))
            print(name, log[-1], flush=True)
    sources = [
        Path(__file__),
        ROOT / "affective_indirect_fit.py",
        ROOT / "affective_turns.py",
        ROOT / "resumption_train.py",
        ROOT / "affective_span_tune.py",
        ROOT / "floor_observation.py",
        ROOT / "turntaking_phrases.py",
    ]
    meta = dict(
        name=name,
        parent=BASE if temporal else parent,
        updated_from=digest(ROOT / "adapters" / (parent + ".pt")),
        sources={p.name: digest(p) for p in sources},
        seed=seed,
        steps=steps,
        ledger=sha256(b"".join(sorted(seen))).hexdigest(),
        distinct=len(seen),
        log=log,
    )
    if temporal:
        meta["labels"] = REQUEST
    ck = dict(meta=meta, model=net.state_dict())
    if not temporal:
        ck.update(cues=net.cues, actions=net.actions)
    with path.open("xb") as f:
        torch.save(ck, f)
    (ROOT / "results" / ("train_" + name + ".json")).write_text(
        json.dumps(dict(meta, sha256=digest(path)), indent=2) + "\n", encoding="utf8"
    )


if __name__ == "__main__":
    train(True, 1400, 849596)
    train(False, 1200, 853154)

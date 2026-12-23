"""Match reported feelings to participants across changes of word order.

Each batch includes matched reports that share a person and a feeling but
change where the name occurs. Person spans are supervised independently of
the feeling heads; there is no reward for guessing a name in an ambiguous
question. Dialogue records and browser probes are excluded.
"""

import json
from hashlib import sha256
from pathlib import Path
from random import Random

import torch
from torch.nn import functional as F

from .affective_delta import BASE, REQUEST, DeltaReader
from .affective_memory import LABELS
from .affective_span_tune import NEXT, augmented
from .affective_turns import MOODS, NAMES
from .concept_train import ROOT
from .continual import digest
from .neural_dialogue import restore
from .timeline import batch_text

NAME = "n1_affective_temporal_indirect"


def pair(r):
    def pick(words):
        return r.choice(words.split("|"))

    name = (
        r.choice(NAMES)
        if r.randrange(5) == 0
        else "".join(chr(r.randrange(0x4E00, 0x9F00)) for _ in range(r.choice((2, 2, 2, 3, 3, 4))))
    )
    a, b = r.sample(list(MOODS), 2)
    x = pick(MOODS[a])
    y = pick(MOODS[b])
    sub = pick("他|她|自己|他自己|她自己||")
    lead = pick(
        "后来|再过了一会|之后|刚才|刚刚|接着|其实|又过了几天|很快，|我想起来了，|然后||等了很久，|听说|就在这时，|方才|当时|今天早上|我还记得，"
    )
    verb = pick(
        "告诉我|跟我讲|和我说|发消息说|对我说|来信说|跟我说|说|跟我提到|向我透露|回来说|承认|说起|给我留言说|跟大家说|跟我坦白|提到"
    )
    prop = pick("有点|很|有些|相当|真的很|挺|也有点|其实很|还是有点|一直很|比较||")
    tail = pick("。|！|了。||的。|……|呢。|啊。|的样子。|来着。")
    me = (
        "" if r.randrange(4) else pick("，我却|，不过我|，但我觉得|，我其实很|，可我现在|，我反而挺") + y
    )
    mood = b if me else "keep"
    tag = pick("说|感到|说自己|说他|说她|感觉")
    first = name + tag + x + me + tail
    last = (
        pick(
            f"{lead}{name}{verb}{sub}{prop}{x}|{name}{lead}{verb}{sub}{prop}{x}|{lead}我听{name}说{sub}{prop}{x}|{lead}{name}{verb}，{sub}{prop}{x}"
        )
        + me
        + tail
    )
    return [(s, mood, a, "plain", "report", name) for s in (first, last)]


def queries(r):
    def pick(words):
        return r.choice(words.split("|"))

    pre = pick("请|麻烦你|还有，|我想让你|你能不能|我想知道，|试试|那你|可以|现在|你能|要不|||")
    who = (
        pick("他|她|那个人|对方")
        if r.randrange(3)
        else "".join(chr(r.randrange(0x4E00, 0x9F00)) for _ in range(r.choice((2, 2, 3))))
    )
    ref = "" if who in ("他", "她", "对方", "那个人") else who
    verb = pick(
        "说下|说说|讲讲|聊聊|描述一下|形容一下|讲一下|单独讲|回忆一下|只讲|只说说|只谈谈|简单说说"
    )
    feeling = pick("感受|感觉|心情|情绪|心境")
    post = pick("？|吗|吧|。|呢|呀|？|可以吗|好吗|怎么样|呢？|好吧|是什么|咋样了|如何|")
    k = r.randrange(5)
    if k < 2:
        time = pick("原本|最开始|原来|先前|改口前|之前|一开始|刚开始|原先|最早|先前|更正前|起初")
        s = pick(
            f"{verb}{who}{time}的{feeling}|{time}{who}的{feeling}呢|{verb}{time}{who}的{feeling}|{who}{time}有什么{feeling}|{who}{time}是什么{feeling}|{verb}{who}在{time}的{feeling}"
        )
        return pre + s + post, "keep", "keep", "plain", "prior_peer", ref
    if k == 2:
        obj = pick(
            "地址|座位|想法|任务|选择|名字|方案|意见|计划|地点|立场|偏好|位置|行程|名次|数量|价格"
        )
        s = pick(
            f"{verb}{who}的{obj}有什么变化|{verb}前后{obj}有变化的是谁|{verb}我和{who}的{obj}前后差别|{who}让我问你{obj}变了没|{who}的{obj}和谁的不一样|{verb}{who}之前的{obj}"
        )
        return pre + s + post, "keep", "keep", "plain", "base", ""
    t = pick("前后|原来和现在|先后|开头和现在|刚才到现在|两次|开始和后来")
    change = pick("变化|区别|差别|不同|改变|差异")
    s = pick(
        f"{t}有{change}的是哪位|{feeling}有{change}的那个人是谁|{t}{feeling}有{change}的是谁|{verb}{t}{feeling}的{change}|{verb}我们的{feeling}{t}有什么{change}|刚才是什么{feeling}，{verb}{t}的{change}|{t}的{feeling}有什么{change}|{verb}这两次{feeling}的{change}"
    )
    return pre + s + post, "keep", "keep", "plain", "delta", ""


def fit(steps=1800, seed=741911):
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    r = Random(seed)
    path = ROOT / "adapters" / (NAME + ".pt")
    if path.exists():
        raise FileExistsError(path)
    model = DeltaReader.trainable()
    model.load_state_dict(restore(NEXT)["model"])
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=0.00028, weight_decay=0.003, foreach=False)
    decay = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=0.000035)
    log = []
    records = set()
    n = correct = 0
    for i in range(1, steps + 1):
        rows = [v for _ in range(5) for v in pair(r)]
        rows.extend(queries(r) for _ in range(6))
        rows.extend(augmented(r) for _ in range(16))
        texts = []
        targets = []
        for q, me, other, ask, intent, ref in rows:
            if not q or len(q) > 94:
                raise ValueError("lesson outside attention width")
            records.add(sha256(q.encode()).digest())
            s = q.index(ref) + 1 if ref else 0
            e = s + len(ref) - 1 if s else 0
            targets.append(
                [
                    items.index(v)
                    for items, v in zip((*LABELS, REQUEST), (me, other, ask, intent), strict=True)
                ]
                + [s, e]
            )
            texts.append(q)
        gold = torch.tensor(targets).T
        pred = model.features(batch_text(texts)[0])
        classification = sum(
            w * F.cross_entropy(x, y)
            for w, x, y in zip((1, 1, 0.8, 1.5, 1.4, 1.4), pred, gold, strict=True)
        )
        paired = sum(
            (x[:10:2].softmax(-1) - x[1:10:2].softmax(-1)).square().sum(-1).mean() for x in pred[:4]
        )
        loss = classification + 0.35 * paired
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1, error_if_nonfinite=True)
        opt.step()
        decay.step()
        correct += int((torch.stack([x.argmax(1) for x in pred]) == gold).all(0).sum())
        n += len(rows)
        if i % 200 == 0 or i == steps:
            log.append(dict(step=i, n=n, correct=correct, loss=round(float(loss.detach()), 6)))
            print(log[-1], flush=True)
            n = correct = 0
    meta = dict(
        name=NAME,
        parent=BASE,
        updated_from=digest(ROOT / "adapters" / (NEXT + ".pt")),
        seed=seed,
        steps=steps,
        labels=REQUEST,
        matched_pairs=5 * steps,
        sources={
            p.name: digest(p)
            for p in (
                Path(__file__),
                ROOT / "affective_span_tune.py",
                ROOT / "affective_turns.py",
                ROOT / "affective_delta.py",
            )
        },
        log=log,
        distinct=len(records),
        ledger=sha256(b"".join(sorted(records))).hexdigest(),
    )
    with path.open("xb") as f:
        torch.save(dict(model=model.state_dict(), meta=meta), f)
    (ROOT / "results" / ("train_" + NAME + ".json")).write_text(
        json.dumps(dict(meta, sha256=digest(path)), indent=2) + "\n", encoding="utf8"
    )


if __name__ == "__main__":
    fit()

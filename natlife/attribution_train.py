"""Match requests for evidence with typed, independently composed explanations."""

import itertools
import json
import time
from pathlib import Path
from random import Random

import torch
from torch.nn import functional as F

from .attribution import WIDTH, Attributor
from .concept_train import ROOT
from .continual import digest
from .discourse_train import lesson
from .growth_language import EDGES
from .neural_dialogue import restore
from .studio import OBJECTS, SCENES, SPEAKERS
from .timeline import batch_text

CLAUSES = {
    "container": ("〽装在㊣里", "〽收在㊣里面", "〽放进了㊣", "〽在㊣里"),
    "located": ("〽在㊣", "〽的位置是㊣", "〽就在㊣", "〽在㊣那边"),
    "carrier": ("〽由㊣保管", "〽交给了㊣", "〽在㊣手上", "〽是㊣拿着的"),
    "type": ("〽属于㊣", "〽是一种㊣", "〽归在㊣这一类", "〽是㊣"),
    "use": ("〽可以用来㊣", "〽的用途是㊣", "〽能用来㊣", "〽可以㊣"),
    "trait": ("〽的特点是㊣", "〽有个特点，㊣", "〽的特征是㊣", "〽的特点是㊣"),
}
START = ("你之前提过，", "我记得你说过，", "依据是你提到的这些信息，", "我是这样串起来的，")
CAT = ("喵，你之前说过，", "我记得呀，", "喵，我记住的线索是，", "顺着你说的找呀，")


def target(i, first, last, variant, cat):
    pre = (CAT if cat else START)[variant] if first else ("而", "还有", "另外，", "我还记得")[variant]
    return (
        pre + CLAUSES[EDGES[i]][variant] + (("喵。" if cat and variant == 1 else "。") if last else "，")
    )


def speech():
    labels = list(itertools.product(range(len(EDGES)), range(2), range(2), range(4), range(2)))
    strings = [target(*x) for x in labels]
    letters = sorted(set("".join(strings)) - {"〽", "㊣"})
    ids = {c: i + 4 for i, c in enumerate(letters)}
    ids.update({"〽": 2, "㊣": 3})
    y = torch.zeros(len(labels), WIDTH, dtype=torch.long)
    for i, text in enumerate(strings):
        row = [ids[c] for c in text] + [1]
        y[i, : len(row)] = torch.tensor(row)
    return letters, torch.tensor(labels), y


def sample(r):
    def choose(s):
        return r.choice(s.split("|"))

    p = r.random()
    place = r.choice(SCENES)
    thing = r.choice(OBJECTS)
    who = r.choice(SPEAKERS)
    if p < 0.33:
        x = lesson(r)
        return x[0], int(x[1] in ("reason", "clarify"))
    if p < 0.56:
        s = choose(
            "到底在哪|再说一次|你觉得这个地方怎么样|这个名字怎么读|我喜欢P|你为什么喜欢P|你怎么称呼我|为什么我这么笨|你会不会说话|怎么去P|我到P要多久|附近有什么|那O呢|W有什么特点|换个话题|为什么下雨|你知道什么是爱吗|我想知道你是谁|我猜的|我不是在问你怎么知道的|不用解释|别说原因|怎么还没到P|谁有O|W说的话是什么意思|那你能给我介绍一下P吗|你是怎么学会说话的|你喜欢我什么|为什么人会做梦|怎么把O修好|说个故事|你知道O在哪里吗|我想知道W在哪里|我为什么叫W|我能跟你聊天吗|怎么把O放回去"
        )
        y = 0
    else:
        s = choose(
            "哪儿得出的|你咋知道的|为啥是P|O怎么就到了P|你是怎么找到它的|怎么想的|为什么你说在P|理由呢|证据是什么|说下你刚才用到了哪些话|把你找到的线索说一下|从什么地方看出来的|给个依据|我啥时候告诉过你|你是怎么推的|你根据哪几句话判断的|为啥|为什么|这结论从哪来的|解释下这个回答|能详细说一下这中间的关系吗|你把这些怎么连起来的呢|说说推断依据|你有什么根据|怎么确定的|怎么判断是W|从哪几步得出来的|怎么得知的|根据呢|怎么推出O在P|你从我哪句话听出来的|为什么是这个答案|你怎么知道O归W|请讲清楚你刚才是怎么知道的|这些信息怎么串起来|你是如何把它们联系起来的|能把过程说一下吗|有啥线索|你看到了什么证据|是怎么确认的|依据是什么啊|我没有直接这么说过，你怎么猜出来的|你为什么认为是那儿|那是根据什么说的|说说具体理由|怎么算出来的"
        )
        y = 1
    lead = choose(
        "你说起P，|那么|啥，|你提到P，|刚才那个，|你刚刚说「O在P」，|你说的是W，|喔，|可是，|我其实想问，|嗯，|||||||||"
    )
    end = choose("啊|呀？|呢？|吗|嘛|？|。|？|，说来听听|，我没听明白|呀|?|？||")
    return (lead + s + end).replace("O", thing).replace("W", who).replace("P", place), y


def train(name="n1_attribution", seed=435297, steps=3200):
    r = Random(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    alpha, f, y = speech()
    model = Attributor(alpha)
    with torch.no_grad():
        model.tok.weight.copy_(restore("n1_sprout_clues")["model"]["tok_emb.weight"])
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0022)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps, eta_min=0.00013)
    t = time.monotonic()
    for i in range(1, steps + 1):
        batch = [sample(r) for _ in range(28)]
        text, label = zip(*batch, strict=True)
        logit = model.cue(batch_text(text)[0])
        x = torch.randint(len(f), (18,))
        words = model.clause(*f[x].T)
        loss = F.binary_cross_entropy_with_logits(
            logit, torch.tensor(label, dtype=torch.float)
        ) + F.cross_entropy(words.transpose(1, 2), y[x], ignore_index=0)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1, error_if_nonfinite=True)
        optimizer.step()
        sched.step()
        if i == 1 or i % 400 == 0:
            print(i, loss.item(), round(time.monotonic() - t, 2), flush=True)
    with torch.inference_mode():
        expected = y > 0
        exact = ((model.clause(*f.T).argmax(-1) == y) | ~expected).all(1).sum().item()
        text, label = zip(*(sample(r) for _ in range(2500)), strict=True)
        ok = model.cue(batch_text(text)[0]).sigmoid() > 0.85
        missed = (torch.tensor(label).bool() & ~ok).sum().item()
        false = (~torch.tensor(label).bool() & ok).sum().item()
    stats = dict(
        source=digest(Path(__file__)),
        model=digest(ROOT / "attribution.py"),
        seed=seed,
        steps=steps,
        clauses=len(f),
        exact=exact,
        examples=len(text),
        false=false,
        miss=missed,
        params=sum(p.numel() for p in model.parameters()),
    )
    print(stats, flush=True)
    if exact != len(f):
        raise RuntimeError("incomplete clause fit")
    path = ROOT / "adapters" / (name + ".pt")
    torch.save(dict(model=model.state_dict(), alphabet=alpha), path)
    stats["sha256"] = digest(path)
    (ROOT / "results" / ("train_" + name + ".json")).write_text(
        json.dumps(stats, indent=2) + "\n", encoding="utf8"
    )


if __name__ == "__main__":
    train()

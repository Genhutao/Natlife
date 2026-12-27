"""Train chronology and source binding jointly on independently generated contrasts.

Synthetic questions only. No chat records, evaluator files, held-out answers,
position IDs, previous evidence or user feedback enter the learner.
"""

import json
import math
from collections import Counter
from hashlib import sha256
from random import Random
from time import monotonic

import torch
from torch.nn import functional as F

from .claims_train import batch
from .conversation_transfer import DEPS, INNER, blocks
from .place_bound_fit import mark
from .place_order import NAME, ORDERS, SCHEMA, OrderedLens
from .place_view import Lens
from .statement_source_course import item, pick, site
from .statement_source_spans import entity
from .utterance_scope import ROOT
from .utterance_scope_train import digest

SEED = 733181
STEPS = 2800
SOURCES = (*DEPS, "place_order", "place_order_fit", "claims", "quantity_net")


def family(r):
    def p(s):
        return pick(r, s)

    thing = entity(r, item, (1, 2, 2, 2, 3, 3, 4, 5))
    place = entity(r, site, (1, 2, 2, 2, 3, 3, 3, 4, 4, 5))
    lead = p(
        "||||||||||那|那|还有|嗯，|哦对了，|好，|再说|再问问|顺便，|我说的是|能不能说说|关于|说回|回到|那件事，|说到|刚才|之前|前面|对了|对了，|等等，|那关于|至于"
    )
    tail = p("|||||？|？|？|?|啊|呀|啊？|呀？|呢|呢？|，还记得不|来着|来着？|，能想起来吗|，记得吗")
    loc = p("在|在|在|放在|去了|落在|留在|被放在|丢在|挪到|放到了|遗落在|就在|还在")
    val = r.choice(
        ("Y", "Y", "Y", "Y", "X" + loc + "Y", loc + "Y", "X" + loc + "Y", "X" + loc + "Y", "在Y")
    )
    noun = p(
        "的事|这个地点|的那个说法|这个地方|那块地方|的消息|这件事|这个说法|这个消息|这句话|那条消息|的说法|那边|那地方|这个位置|那个地方|那一带|那个地点|那档事|的传闻|的线索|那件事|的事儿|的这个说法|这个线索|那儿|那处"
    )
    what = val + r.choice((noun, noun, noun, "", ""))
    verb = p(
        "提到|提起|说起|讲过|提过|说过|聊起|提及|谈到|说到|提|说|提到过|说起过|提起过|讲到|提了|提到过|讲的"
    )
    who = p("谁|谁|哪个人|哪位|哪一个人|谁呀|谁啊")
    start = p("最先|最早|最初|头一个|起先|第一个|一开始|开头|最开始|头一位|最先|最初|首先")
    end = p("最后|最后一个|最近|刚刚才|最晚|最后一位|最后一次|最近一次|末尾|最后才|最后面|刚刚|最后又")
    plural = p(
        "哪几位|都有哪些人|有哪些人|有谁|有哪几人|都有谁|哪些人|谁和谁|哪几个人|哪些朋友|哪几人|哪几个"
    )
    link = p(
        "是谁|的人是谁|的是哪位|的那位是谁|的是谁|的人叫什么|的人是哪位|的是哪个人|的那人是谁|的又是谁|的到底是谁"
    )
    claim = p(
        "谁说的|谁讲的|谁告诉你的|听谁说的|听谁讲的|谁跟你提的|谁给的消息|谁提供的|哪个人说的|哪位说的|谁提出来的|谁提的|谁传出来的|从谁那里听来的|听谁提到的|谁跟你说的|谁传的|谁提起的|谁说过的|从哪里听来的"
    )
    sep = p("|||||||，|，|，| |、|……")

    def draw(adverb):
        return r.choice(
            (
                adverb + verb + what + link,
                adverb + verb + what + link,
                adverb + who + verb + what,
                who + adverb + verb + what,
                what + sep + adverb + "是" + claim,
                what + sep + adverb + "是" + claim,
                what + sep + "是" + adverb + claim,
                what + "，" + adverb + claim,
                adverb + "是" + claim + "，" + what,
            )
        )

    normal = r.choice(
        (
            verb + what + link,
            verb + what + link,
            what + sep + "是" + claim,
            what + sep + claim,
            "是谁" + verb + what,
            who + verb + what,
        )
    )
    group = r.choice(
        (
            plural + verb + what,
            what + sep + plural + verb,
            "说过" + what + "的" + plural,
            "提到" + what + "的" + plural,
        )
    )
    # Keep each temporal contrast on the same topic. No temporal labels on
    # replay rows, some of which use a different sense of "first".
    return [
        (mark("nearest", lead + text + tail, thing, place), i)
        for i, text in enumerate((normal, draw(start), draw(end), group))
    ]


def stream(seed=SEED):
    r = Random(seed)
    prior = blocks(INNER, seed + 1009)
    while True:
        rows = [(s, -100) for s in next(prior)[:16]]
        for _ in range(4):
            rows.extend(family(r))
        if max(len(row.text) for row, _ in rows) > 94:
            raise ValueError("long source question")
        r.shuffle(rows)
        yield rows


def update(h, rows):
    for row, label in rows:
        h.update(
            (json.dumps((row.text, row.intent, row.slots, label), ensure_ascii=False) + "\n").encode()
        )


def loss(net, rows):
    x, y = batch([r for r, _ in rows])
    z = net(*x)
    main = sum(F.cross_entropy(a, b, label_smoothing=0.006) for a, b in zip(z[:3], y[:3], strict=True))
    pt = F.cross_entropy(z[-1].flatten(0, 1), y[-1].flatten(), reduction="none").view(-1, 6)
    order = F.cross_entropy(z[3], torch.tensor([label for _, label in rows]), label_smoothing=0.012)
    return main + 2 * (pt * torch.where(y[-1] > 0, 3.0, 0.36)).mean() + 0.82 * order


def train():
    torch.set_num_threads(1)
    torch.manual_seed(SEED)
    name = ROOT / "adapters" / (NAME + ".pt")
    report = ROOT / "results" / ("train_" + NAME + ".json")
    if name.exists() or report.exists():
        raise FileExistsError(NAME)
    source = {n + ".py": digest(ROOT / (n + ".py")) for n in SOURCES}
    parent = ROOT / "adapters" / (INNER + ".pt")
    base = digest(parent)
    net = OrderedLens.extend(Lens.load(INNER)).train()
    net.emb.requires_grad_(False)
    params = [p for p in net.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, weight_decay=0.006)
    h = sha256()
    clock = monotonic()
    history = []
    counts = Counter()
    data = stream()
    for pos in range(1, STEPS + 1):
        rows = next(data)
        update(h, rows)
        counts.update(ORDERS[label] if label >= 0 else "replay" for _, label in rows)
        opt.param_groups[0]["lr"] = (0.000052 + 0.000235 * (1 + math.cos(math.pi * pos / STEPS))) * min(
            1.0, 0.3 + pos / 90
        )
        opt.zero_grad(set_to_none=True)
        error = loss(net, rows)
        error.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
        opt.step()
        if not pos % 280 or pos == STEPS:
            history.append(
                dict(step=pos, loss=float(error.detach()), elapsed=round(monotonic() - clock, 2))
            )
            print(NAME, history[-1], flush=True)
    if digest(parent) != base or any(digest(ROOT / k) != v for k, v in source.items()):
        raise ValueError("source changed")
    with name.open("xb") as f:
        torch.save(dict(schema=SCHEMA, model=net.state_dict(), history_sha256=h.hexdigest()), f)
    meta = dict(
        seed=SEED,
        steps=pos,
        requested_steps=STEPS,
        batch=len(rows),
        rows=sum(counts.values()),
        counts=counts,
        parent=INNER,
        parent_sha256=base,
        parameters=sum(p.numel() for p in params),
        checkpoint=name.name,
        sha256=digest(name),
        sources_sha256=source,
        row_sha256=h.hexdigest(),
        history=history,
        scope="Synthetic role, order and pointer supervision. No held-out performance implied.",
    )
    with report.open("x", encoding="utf8") as f:
        json.dump(meta, f, indent=2)
        f.write("\n")


if __name__ == "__main__":
    train()

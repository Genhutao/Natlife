"""Continue two existing readers on the same conversations with ellipsis and conflicting claims.

A turn may be addressed to the listener, a report of someone else's words,
or a line the user wants edited. Only live questions have pointers to the
object and the stated location. Target labels come from generation, not from
the student's answers, regular expressions or conversation logs.
"""

from __future__ import annotations

import json
import math
from collections import Counter
from hashlib import sha256
from itertools import islice
from random import Random
from time import monotonic

import torch
from torch.nn import functional as F

from .claims_train import batch
from .place_bound_fit import NAME as LENS
from .place_bound_fit import examples, fingerprint, mark
from .place_view import BOUND_SCHEMA, Lens
from .place_view_lessons import Phrase
from .statement_source_course import item, name, pick, site
from .statement_source_spans import entity
from .utterance_scope import LIMIT, ROOT, SCHEMA, UtteranceScope
from .utterance_scope_course import compose
from .utterance_scope_train import digest, objective, update
from .utterance_transfer import stream as replay
from .utterance_transfer_fit import TAG as BASE
from .utterance_transfer_fit import extend
from .voice_continuity import lesson

OUTER = "utterance_scope_v4"
INNER = "n1_place_view_focus"
SEED = 620713
STEPS = 2300
DEPS = (
    "conversation_transfer",
    "utterance_scope",
    "utterance_scope_course",
    "utterance_scope_train",
    "utterance_transfer",
    "utterance_transfer_fit",
    "voice_continuity",
    "place_bound_fit",
    "place_attribution",
    "place_view",
    "claims_train",
    "statement_source_spans",
    "statement_source_course",
)


def mention(r):
    def p(s):
        return pick(r, s)

    x = entity(r, item, (1, 2, 2, 2, 3, 3, 4))
    y = entity(r, site, (1, 2, 2, 3, 3, 3, 4, 5))
    person = entity(r, name, (2, 2, 3))
    lead = p(
        "|||||||||嗯，|那|那刚才|那么|前面|我问一下|之前|我是说|最早|一开始|后来|刚刚|请告诉我|等下，|能不能告诉我|那关于|当时|说回|至于|对了，|你知道|关于"
    )
    end = p("||？|？|?|呢|，还记得吗|啊|呀|呀？|来着|来着？|，能说说吗|，你有印象没")
    where = p(
        "在|在|在|还在|放在|被放在|被藏在|落在|落在|留在|搁在|掉在|丢在|遗落在|放到了|留在了|放在了|明明在|就在|移到了|跑去了|掉到|在了"
    )
    msg = r.choice(("X" + where + "Y", "X" + where + "Y", where + "Y", "Y"))
    sep = p("，|，|、|：| |……|。|；")
    extra = p(
        "的说法|这件事|这个说法|这条消息|的消息|这一说|这事|这句话|那个说法|这个线索|的事|那件事|的传闻|的那个消息|这个消息|那句话|这一句|的这个说法"
    )
    ask = p(
        "是谁传的|谁提的|是谁先提起来的|的出处是谁|到底是听谁说的|谁讲的|是谁最先说的|是从哪位那儿听说的|是谁提到过|是谁提供的|来自谁|是从谁那来的|的消息来源是谁|是谁说过的|是谁讲的|是谁告诉你的|是哪位说过的|是哪几个人说的|谁提起过|哪几个人这么说过|有谁提过|是哪位先讲的"
    )
    form = r.choice(
        (
            msg + extra + ask,
            msg + extra + ask,
            msg + p("是谁说的|是谁最先说的|谁说的|谁说过|你听谁说的|这个是谁提出来的|谁提的"),
            p("最先说|提到|当初提过|最早说过|提过|说|说过|之前说|最早讲|最初提及|最早提到|曾经说|提起过")
            + msg
            + p(
                "的人是谁|的是谁|的有谁|的是哪几位|的都有谁|的那个人叫什么|的人叫什么|的是哪个人|的人是哪一位"
            ),
            p(
                "谁说|哪位说|谁跟你说|谁讲过|哪几个人说|最早谁提过|是谁说过|你是听谁说|听谁提到|哪个人说|你听哪个人讲|谁提出来说|谁提到|你听谁说过|有谁说过|刚刚是谁说的"
            )
            + msg,
            "X"
            + p("是哪里来的消息，|的位置，|的去向，|的下落，|的事情，")
            + p("听谁讲的|谁最先告诉你的|从谁那里得知的|有谁提过"),
            p(
                "那条消息|这个说法|那个消息|这个消息|那个位置|那件事|你刚说的事|你听到的消息|那个地方|这个地点|那个说法|这条线索|这个结论|这事|信息"
            )
            + ask,
        )
    )
    focus = mark("nearest", lead + form + end, x, y)
    body = "X" + where + "Y"
    mode, q = r.choice(
        (
            (
                "truth",
                p(
                    "你确定|你真能确定|已经确定|这能确定|有没有证据|你确认|真能确认|你敢肯定|这个已经核实|已经核实|这消息确认过了|你有把握|这件事核实过了|这消息可靠吗|你确信|这个地方确定|消息属实|有证据吗|这句话靠得住|是真的吗|你真的有把握"
                )
                + "吗",
            ),
            (
                "truth",
                p("究竟|你能确认|所以|算起来|实际上|真的|事实上|最后|听完这些|原来|现在")
                + "X"
                + p(
                    "在什么地方|在哪里|到底在哪儿|究竟在哪|到底在哪个地方|真正放在哪儿|最后放哪儿|实际在哪边|在何处|真在Y吗|确实在Y吗|就在Y吗|还在Y吗|真的在Y吗|会在Y吗|是放在Y的吗"
                ),
            ),
            (
                "agent",
                p("查证|确认|核实|亲眼看见|亲自见到") + body + p("的是谁|的人叫什么|的是哪位|的人有谁"),
            ),
            (
                "outer",
                msg
                + extra
                + p(
                    "最后是谁转告你的|是哪位传给你的|最外面是谁传出来的|是由哪个人转达的|是谁直接跟你讲的"
                ),
            ),
            (
                "truth",
                "X"
                + p(
                    "应该在哪儿找|到底放在哪里|现在到底在哪|在哪里来着|该去哪里找|确定是在Y吗|还在Y吗|真在Y吗|真的还在Y吗"
                ),
            ),
            (
                "skip",
                p(
                    "你为什么这么认为|谁说我不喜欢|怎么会这么想|你觉得我在开玩笑吗|我什么时候说过|我到底是谁|谁说的我想吃东西|谁把X给了你|你是哪里人|我想听你讲一讲|你喜欢这个地方吗|你的名字是谁起的|谁是你的朋友|你能告诉我你是谁吗|你是听谁说我不开心的|谁说我不爱吃饭|这是哪里来的小猫|你好，我是"
                )
                + person,
            ),
        )
    )
    question = mark(mode, lead + q + end, x, y)
    live = r.choice(
        (
            (
                "report",
                person
                + p(
                    "说|提到|说过|告诉我，|告诉我|提到过|跟我说|说他看见|对我说过|曾经说|刚打电话来说|告诉大家"
                )
                + body.replace("X", x).replace("Y", y),
            ),
            (
                "assertion",
                p(
                    "我确认|后来我确认了，|我亲眼看见|刚才我发现|我刚核实，|经核实，|改正下，|纠正一下，|我本人查过，|我看过了，|我查到了，|刚去看了，|我发现|其实|我最后确认"
                )
                + body.replace("X", x).replace("Y", y),
            ),
        )
    )
    return focus, question, (live[0], live[1] + p("||。|！|。|啊"))


def interchange(r):
    def p(s):
        return pick(r, s)

    mood = p(
        "喜欢我|不想离开|关心我|有点害羞|很喜欢自己|愿意陪我|不讨厌我|在意我|想念我|还记得我|爱我|愿意跟我聊天|听懂了|知道了|舍不得我|替我高兴|喜欢这种生活|更欣赏自己"
    )
    sep = p("，|，|。|！|| |……")
    form = p(
        "换个角度|换个句子|换种表达|不用刚才的词|用新句子|换个说法|换句话|用别的动作|拐弯说一下|别照搬刚才的话|换一种方式|换种口气|换个方式|说点不一样的|用你自己的话|换成别的说法|不要重复|换种语气|别说一样的|换一种讲法|再换一版|别重复上一句"
    )
    ask = p(
        "说你|说说你|告诉我你|表达一下你|表示你|说一遍你|再说一次你|让人感觉你|说出你|怎么说你|让我知道你|表现一下你|再讲一遍你|说一句你"
    )
    live = r.choice(
        (
            form + sep + ask + mood,
            ask + mood + sep + form,
            "那你" + form + ask + mood,
            "我想听你" + form + ask + mood,
        )
    )
    framed = (
        p(
            "替我翻译|帮忙改一下这个句子|把这句对白读出来|我只是举例|翻译一下这句话|给这句话标拼音|请原样复述|我的台词是"
        )
        + p("：|:|，")
        + "“"
        + live
        + "”"
    )
    return live, framed


def outer(seed):
    r = Random(seed)
    prior = replay(seed + 13)
    while True:
        if r.random() < 0.54:
            yield next(prior)
            continue
        v = r.random()
        if v < 0.4:
            ask, ctrl, live = mention(r)
            u = r.choice((ask, ctrl))
            yield compose(live)
            yield compose(("interaction", u.text))
        elif v < 0.83:
            row = r.choice(lesson(r))
            x = row[0]
            yield compose(("assertion" if row[1] == "ordinary" else "interaction", x))
            if r.random() < 0.51:
                yield compose(
                    r.choice(
                        ("这是台词：", "只做句法分析：", "请照着读：", "翻成英语：", "帮我复述一下：")
                    )
                    + "“"
                    + x
                    + "”"
                )
        else:
            live, framed = interchange(r)
            yield compose(("interaction", live))
            yield compose(framed)


def blocks(tag, seed=SEED):
    r = Random(seed + 37)
    if tag == INNER:
        while True:
            old = examples(r)
            r.shuffle(old)
            rows = old[:19]
            for _ in range(5):
                x, y, live = mention(r)
                rows.extend((x, y))
                if len(rows) < 30:
                    rows.append(Phrase(live[1], "assert"))
            rows = rows[:32]
            r.shuffle(rows)
            assert len(rows) == 32 and max(len(x.text) for x in rows) <= 94
            yield rows
    elif tag == OUTER:
        data = (x for x in outer(seed) if len(x.text) <= LIMIT)
        while True:
            rows = sorted(islice(data, 36 * 5), key=lambda x: len(x.text))
            for i in r.sample(range(5), 5):
                yield rows[i * 36 : (i + 1) * 36]
    else:
        raise ValueError("incompatible learner")


def inner_loss(net, rows):
    x, y = batch(rows)
    pred = net(*x)
    loss = sum(
        F.cross_entropy(o, g, label_smoothing=0.006) for o, g in zip(pred[:3], y[:3], strict=True)
    )
    bounds = F.cross_entropy(pred[-1].flatten(0, 1), y[-1].flatten(), reduction="none").view(-1, 6)
    return loss + 2 * (bounds * torch.where(y[-1] > 0, 3.0, 0.36)).mean()


def train(tag):
    torch.set_num_threads(1)
    torch.manual_seed(SEED)
    is_outer = tag == OUTER
    if not is_outer and tag != INNER:
        raise ValueError("unknown reader")
    base = BASE if is_outer else LENS
    path = ROOT / "adapters" / (tag + ".pt")
    report = ROOT / "results" / (tag + "_train.json" if is_outer else "train_" + tag + ".json")
    if report.exists() or path.exists():
        raise FileExistsError(tag)
    old = ROOT / "adapters" / (base + ".pt")
    deps = {s + ".py": digest(ROOT / (s + ".py")) for s in DEPS}
    if is_outer:
        parent = UtteranceScope.load(old)
        model = extend(parent.model, {c for x in islice(outer(SEED), 15000) for c in x.text})
    else:
        model = Lens.load(base)
        if not model.location_reader:
            raise ValueError("expected location pointer")
        model.emb.requires_grad_(False)
    model.train()
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=0.00055, weight_decay=0.007)
    h = sha256()
    counts = Counter()
    progress = []
    start = monotonic()
    stream = blocks(tag)
    for i in range(1, STEPS + 1):
        rows = next(stream)
        (update if is_outer else lambda h, rows: fingerprint(rows, h))(h, rows)
        counts.update(x.kind if is_outer else x.intent for x in rows)
        opt.param_groups[0]["lr"] = (
            0.000075 + (0.00041 if is_outer else 0.00020) * (1 + math.cos(math.pi * i / STEPS))
        ) * min(1.0, 0.35 + i / 64)
        opt.zero_grad(set_to_none=True)
        loss = (objective if is_outer else inner_loss)(model, rows)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
        opt.step()
        if not i % 250 or i == STEPS:
            progress.append(
                dict(step=i, loss=round(float(loss.detach()), 5), seconds=round(monotonic() - start, 2))
            )
            print(tag, progress[-1], flush=True)
    if any(digest(ROOT / n) != d for n, d in deps.items()):
        raise ValueError("source drift")
    ck = dict(
        schema=SCHEMA if is_outer else BOUND_SCHEMA,
        model=model.state_dict(),
        history_sha256=h.hexdigest(),
    )
    if is_outer:
        ck.update(vocab=model.vocab)
    with path.open("xb") as out:
        torch.save(ck, out)
    meta = dict(
        seed=SEED,
        steps=i,
        requested_steps=STEPS,
        batch=len(rows),
        rows=i * len(rows),
        row_sha256=h.hexdigest(),
        counts=counts,
        checkpoint=path.name,
        sha256=digest(path),
        parent=base,
        parent_sha256=digest(old),
        parameters=sum(p.numel() for p in params),
        sources_sha256=deps,
        history=progress,
        scope="Synthetic speech act or location pointer transfer on CPU. Loss history is training only.",
    )
    with report.open("x", encoding="utf8") as out:
        json.dump(meta, out, indent=2)
        out.write("\n")


if __name__ == "__main__":
    torch.set_num_interop_threads(1)
    train(INNER)
    train(OUTER)

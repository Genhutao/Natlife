"""Joint supervision of multi-source continuations, spatial spans and source chronology."""

import argparse
import json
from collections import Counter
from hashlib import sha256
from random import Random
from time import monotonic

import torch

from .concept_train import ROOT
from .continual import digest
from .place_bound_fit import mark
from .place_order import NAME as PARENT
from .place_order import OrderedLens
from .place_order_fit import SOURCES, loss, stream, update
from .place_survey import KINDS, NAME, SCHEMA, SurveyLens
from .statement_source_course import pick
from .statement_source_spatial import contrast

FILES = (*SOURCES, "place_survey", "place_survey_fit", "statement_source_spatial")


def additions(r):
    def p(s):
        return pick(r, s)

    x, speaker, _, loc, _ = contrast(r)
    front = p("|||||那么|哦，|等一等，|刚才的事，|那|嗯，|还有呢，|对了，|你记得|想想看，|再问一个，")
    tail = p("||？|？|啊|嘛|呀|来着？|啊？|呢|呢？|？|没|吗|吗？|没呀|没有")
    say = p("说|说过|提起|提过|讲过|提到|提到过|告诉你|说了|说起|提及|说到")
    prefix = p("除了他|除他以外|不算她|除了刚才说的那位|除开刚才那位|撇开那个人|除他之外|除了她|那人之外|刚才那个人以外|不算这一位|除了这几位|除去你说的那个|除了这一个|除此之外|不算你刚刚说的|除了先前那位")
    body = p("还有谁|其他人也|还有人|另外有谁|有没有别人|有其他人|还找得到其他人|还有谁也|还有谁还|剩下哪些人也|有没有别的人也|另外还有人|有没有其他人也|谁也|别的人也")
    same = p("同样的话|同一件事|一样的话|过这个地方|相同的话|这个说法|那个位置|相同的位置|这回事|这个地点|这点|那里|这条消息|这件事|那儿|那个地方|这条线索|过这个位置")
    clause = "X" + p("就在|在|还在|丢在|放在|在|藏在|在|落在|留在|放到了") + "Y"
    rel = p("这样|那么|这么|一样地|像他一样|也这么|也这样|同样这么|同样这样")
    join = p("，|，| |，嗯，||呢，|的话，")
    pos = p("最先|最早|开头|头一个|一开始|第一位|第一个|起初|第一个出来")
    end = p("最后|最近|最晚|最后一个|末尾|最后一位|最后一次|最后才")
    who = p("的人是谁|的是哪一位|的是谁|的那人是谁|的那个人是谁|的是哪位|的人叫什么")
    for k, word in (("first", pos), ("last", end)):
        query = r.choice((word + say + clause + who, "谁" + word + say + clause, clause + "是" + word + "听谁说的"))
        yield mark("nearest", front + query + tail, x, loc), KINDS.index(k)
    yield mark("nearest", front + p("都谁|有谁|哪些人|有哪几个人|谁|一共有谁|都有谁|都有哪几位") + say + clause + tail, x, loc), 3
    again = r.choice((
        prefix + join + body + rel + say,
        prefix + join + body + say + same,
        body + say + same, body + rel + say,
        prefix + join + body + p("持相同意见|讲了同一件事|提过同一个地方|说法相同|提过|也提到过|这样讲|这么认为|也说过"),
    ))
    yield mark("nearest", front + again + tail, x, loc), 4
    # Matched negatives: a different activity or a different proposition.
    negative = r.choice((
        prefix + join + body + p("来过|能来帮忙|愿意参加|有空|也考上了|也喜欢|想吃点东西|也报名了|能拿到名额|吃过|表示赞成|跟你一起去|会唱歌"),
        p("翻译|改成陈述句|用粤语念|分析这句|把这句原样重复|台词练习") + "：“" + again + "”",
        speaker + p("问|发来消息说|说了一句|在问|让我转告") + "“" + again + "？”",
    ))
    yield mark("skip", front + negative + tail, x, loc), 0
    actual = p("我|他|她|我们|我自己|我亲自|我专门|我刚刚") + p("去查过了，|瞧过了，|去核实了，|看清楚了，|确认过，|刚看见|找过了，") + clause
    yield mark("assert", actual + p("||。|！"), x, loc), 0


def batches(seed):
    r = Random(seed)
    for block in stream(seed + 731):
        result = block[:20] + list(additions(r)) + list(additions(r))
        if any(not 0 < len(s.text) <= 94 for s, _ in result):
            raise ValueError("oversized question")
        r.shuffle(result)
        yield result


def sources():
    return {s + ".py": digest(ROOT / (s + ".py")) for s in FILES}


def train(tag, steps, seed):
    if not tag.isalnum() or steps < 10:
        raise ValueError("bad options")
    name = NAME + tag
    dst = ROOT / "adapters" / (name + ".pt")
    log = ROOT / "results" / ("train_" + name + ".json")
    if dst.exists() or log.exists():
        raise FileExistsError(name)
    used = sources()
    meta = json.loads((ROOT / "results" / ("train_" + PARENT + ".json")).read_text("utf8"))
    parent = ROOT / "adapters" / meta["checkpoint"]
    if digest(parent) != meta["sha256"] or any(digest(ROOT / p) != h for p, h in meta["sources_sha256"].items()):
        raise ValueError("changed parent")
    torch.manual_seed(seed)
    model = SurveyLens.start(OrderedLens.load(PARENT)).train()
    model.emb.requires_grad_(False)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=0.00035, weight_decay=0.006)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=0.00004)
    data = batches(seed)
    h = sha256()
    counts = Counter()
    history = []
    begin = monotonic()
    for i in range(1, steps + 1):
        rows = next(data)
        update(h, rows)
        counts.update(KINDS[k] if k >= 0 else "replay" for _, k in rows)
        opt.zero_grad(set_to_none=True)
        value = loss(model, rows)
        value.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
        opt.step()
        schedule.step()
        if i == 1 or not i % 240 or i == steps:
            history.append(dict(step=i, loss=round(float(value.detach()), 6), elapsed=round(monotonic()-begin, 2)))
            print(name, history[-1], flush=True)
    if sources() != used or digest(parent) != meta["sha256"]:
        raise ValueError("source changed")
    with dst.open("xb") as f:
        torch.save(dict(schema=SCHEMA, model=model.state_dict(), history_sha256=h.hexdigest()), f)
    report = dict(
        checkpoint=dst.name, sha256=digest(dst), steps=steps, seed=seed, batch=len(rows), counts=counts,
        parent=PARENT, parent_sha256=meta["sha256"], row_sha256=h.hexdigest(), sources=used,
        history=history, parameters=sum(x.numel() for x in params),
        scope="Single-event survey and location pointers. No dialogue history or evaluation labels during training.",
    )
    with log.open("x", encoding="utf8") as f:
        json.dump(report, f, indent=2)
        f.write("\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("tag")
    p.add_argument("--steps", type=int, default=2400)
    p.add_argument("--seed", type=int, default=321971)
    torch.set_num_threads(1)
    train(**vars(p.parse_args()))

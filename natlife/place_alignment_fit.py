"""Two observation heads learn from the same spatial contrasts and speech acts."""

import argparse
from hashlib import sha256
import json
from random import Random
from time import monotonic

import torch
from torch.nn import functional as F

from .claims_train import batch
from .concept_train import ROOT
from .continual import digest
from .place_bound_fit import mark
from .place_order_fit import loss, update
from .place_seek_fit import data as prior_questions
from .place_survey import KINDS, SCHEMA, SurveyLens
from .statement_source import StatementReader
from .statement_source_course import Example, item, name, pick, site
from .statement_source_observed import batches as prior_statements
from .statement_source_spatial import CONTAINERS, update as write
from .statement_source_train import objective, save

BASE = ("n1_place_surveyb", "statement_source_observedb")
NAMES = ("n1_place_survey", "statement_source_observed")
PAIRS = (
    ("上", "下"), ("内", "外"), ("里", "外"), ("前", "后"), ("里头", "外头"),
    ("上面", "底下"), ("前面", "后头"), ("外边", "里面"), ("旁", "边上"),
    ("背后", "跟前"), ("左边", "右边"), ("左侧", "右侧"), ("前方", "后方"),
    ("底部", "顶部"), ("尽头", "拐弯处"), ("里面", "旁边"), ("下方", "上方"),
)


def world(r):
    def p(s):
        return pick(r, s)

    x = item(r)
    a, b = name(r), name(r)
    if r.random() < 0.34:
        a = r.choice("蔡王杨郑贺叶崔段韩何丁") + p("一|安|又|怀|明|七|宁|青|双|小一|晓一|由|一文|一一|七七")
    while a == b:
        b = name(r)
    root = p(CONTAINERS + "|展馆|体育馆|巷口|楼|房|街|山|门|架子|木凳|灶台|地板|车|储物间|棚子|厨房|小车|手提袋|东门|屋|庭院|棉布袋|橱|大门口|店门|院门")
    if r.random() < 0.30:
        root = site(r)
    suffix = r.choice(PAIRS)
    y, z = (root + s for s in r.sample(suffix, 2))
    actual = site(r)
    who = r.choice(("我", "我", "我", "我", "我们", name(r)))
    prefix = p("||||刚才|一会儿后，|事实上|后来|我再补充下，|结果|噢，|听我说，|今天|刚刚")
    suffix = p("||||。|。|呢|呀|啦|啊|！")
    claim = p("X在P|X就在P|X放在P|X藏在P|X在P|X还在P|X落在P|X搁在P|X就放在P|X丢在P|X留在P")
    inspect = (
        "A" + p("自己|亲自||自己又|又|特意|折|立刻|亲身|马上|走|一直|随后|才|赶忙|仔细|回来又|转身就|连忙|回头又")
        + p("回去|跑过去|去现场|去|过去|回到那儿|到那儿|去那边|上前|近前|跑去|走近|绕过去|折回去|回头|走过去|")
        + p("一看|看了看|仔细找了找|亲眼一瞧|瞅了一眼|亲眼瞧过|仔细看了下|又查了一次|仔细核实过|看了个仔细|瞧见了|核对了一下|看过|瞧了瞧|确认完|瞧过|仔细检查过|找了好一阵|亲自找过|仔细检查一遍|看过了|一瞧|瞅了瞅|一瞅")
        + p("，|，|，|，结果|，发现|，原来|。|，确实|，才发现|，看见|，这才知道")
    )
    close = ("A" + p("刚才|刚刚|自己|刚|刚才又|过去|又|特地|确实|") + p("亲眼|亲自|确实|现场|")
             + p("瞅见|见着|看见|看到|见到|瞧见|亲眼发现|看到了|留意到|瞥到|亲眼见着|发现了|瞄见|找到|瞅到了|瞥见|认出|确认过")
             + p("||||了，|，|原来|，看到"))
    core = p("S说|S提到|S提了一嘴|S跟我说|S又说|S也说|S给我讲|听S说|S告诉我|S先前说|S说过|S提过|S也提起|S说起")
    facts = []
    for kind, form, loc, speaker in (
        ("hearsay", core + claim, y, a),
        ("hearsay", core + claim, z, b),
        ("verified", r.choice((inspect, close)) + claim, actual, a),
    ):
        row = Example()
        row.add(prefix)
        row.emit(kind, form, x=x, a=who, p=loc, source=speaker)
        row.add(suffix)
        facts.append(row)
    reject = Example()
    quoted = facts[-1].text
    reject.add(p("他在问我是否|这句话念一遍：|不能说|请把这段译成英文：|我没说|我怀疑是不是|这段台词是|我不敢保证|把这句话复述一下：") + quoted)
    head = p("||||刚才|刚刚|之前|那么|那|话说|所以|现在|对了，|说起来，|想问一下，|再问一下，")
    end = p("||？|？|啊|？|来着|啊？|呢|没|呀|的呀|嘛|来着？|你记得吗")
    say = p("说|提到|提过|说过|讲过|说|提起过|说起|告诉我|说了|说到|提起|讲|传话说")
    location = claim.replace("P", "Y")
    people = p("是谁|是哪一个|是谁啊|有谁|是谁来着|是哪位|是哪几位|又是哪位|又是哪个人|是哪一位|又是谁|到底是谁|究竟是谁")
    saying = p("的人|的那个人|的那位|的|的那几个|的那个|的|的|的人又|的到底")
    chronology = r.choice(("", "", "first", "last", "all"))
    if chronology in ("first", "last"):
        adverb = p("起初|头一个|最先|第一位|最早|头一位|开头") if chronology == "first" else p("最后|最终|最近|末尾|最后一个|最晚")
        form = adverb + say + location + saying + people
    elif chronology == "all":
        form = r.choice((say + location + p("的都有哪几位|的人分别是谁|的都有谁|的人都有哪些|的总共有谁"),
                         p("哪些人|都有谁|都有哪几人|都有哪些人|有几位|哪几个人") + say + location))
    else:
        form = r.choice((say + location + saying + people, say + location + saying + people,
                         location + p("的消息|的说法|这件事|这一说|这一点|") +
                         p("是听谁说的|又是谁提过的|是从谁那儿听来的|是谁讲的|又是从谁那听来的|是谁说的|到底是谁说的|是哪个人提过的|是谁提起来的")))
    query = mark("nearest", head + form + end, x, r.choice((y, z)))
    order = KINDS.index(chronology) if chronology else 0
    again = (p("除开刚才那位，|这个我知道，还有呢，|除此以外，|不算之前提的那个，|先不提这个人，|这人我知道，|先撇开那位，|除了上面这位，|且不管这人，||")
             + p("另外有谁|还听到谁|还听谁|还有哪个人|还听见哪位|是谁也|还有谁|其他哪几位|还有哪些人|其他谁|还从谁那|还有人也|另外哪几个人|还听哪位|除他之外还有谁")
             + p("也说过同一件事|提了相同的位置|也是这样讲的|说到同一个地方|这么说过|提过这个说法|还提过这茬|也这样讲的|说了一样的话|也提起了这个地方|说过同一处|也这样说过|跟他讲得一样|说过同样的事|讲过这回事"))
    other = mark("nearest", head + again + end, x, y)
    negative = mark("skip", head + p("剩下的人|还有谁|还有其他人|其他人|除了他还有人|别人") +
                    p("也都知道吗|也愿意吗|也都赞成吗|也这样做过吗|要吃饭吗|同不同意|也这么干|也同意了吗|能来一下吗|愿意来帮忙吗|会支持他吗|听说过没|也见过他吗|也答应了吗") + end, x, y)
    return (
        (*facts, reject),
        [(mark("assert", row.text, x, y), 0) for row in facts] +
        [(mark("skip", reject.text, x, y), 0), (query, order),
         (other, KINDS.index("remaining")), (negative, 0)],
    )


def streams(seed, mode):
    r = Random(seed)
    for old in (prior_statements(seed + 71, 24) if mode else prior_questions(seed + 71)):
        a, b = world(r), world(r)
        if mode:
            yield old[:16] + list(a[0]) + list(b[0])
        else:
            yield old[:20] + a[1] + b[1]


def train(tag, mode, seed, steps):
    source = int(mode == "source")
    if not tag.isalnum() or steps < 30:
        raise ValueError("invalid run")
    def report(k):
        return ROOT / "results" / ((k + "_train" if source else "train_" + k) + ".json")
    name = NAMES[source] + tag
    dst = ROOT / "adapters" / (name + ".pt")
    if dst.exists() or report(name).exists():
        raise FileExistsError(name)
    meta = json.loads(report(BASE[source]).read_text("utf8"))
    path = ROOT / "adapters" / meta["checkpoint"]
    files = {**meta["sources"], "place_alignment_fit.py": digest(ROOT / "place_alignment_fit.py")}
    def check():
        if digest(path) != meta["sha256"] or any(digest(ROOT / k) != v for k, v in files.items()):
            raise ValueError("changed source or parent")
    check()
    torch.manual_seed(seed)
    if source:
        net = StatementReader.load(path).model.train()
    else:
        prior = SurveyLens.load(BASE[source]).requires_grad_(False)
        net = SurveyLens.load(BASE[source]).train()
        net.emb.requires_grad_(False)
    params = [p for p in net.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=0.00022 if source else 0.00031, weight_decay=0.007)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=0.00003)
    data, h, history, start = streams(seed, source), sha256(), [], monotonic()
    for i in range(1, steps + 1):
        rows = next(data)
        opt.zero_grad(set_to_none=True)
        if source:
            write(h, rows)
            value, _, _ = objective(net, rows, replace=0.032)
        else:
            update(h, rows)
            value = loss(net, rows)
            old, _ = batch([row[0] for row in rows[:20]])
            with torch.no_grad():
                targets = prior(*old)
            penalty = sum(
                F.kl_div((q/1.5).log_softmax(-1), (p/1.5).softmax(-1), reduction="none").sum(-1).mean()
                for p, q in zip(targets, net(*old), strict=True)
            )
            value = value + 0.63 * penalty
        value.backward()
        torch.nn.utils.clip_grad_norm_(params, 1, error_if_nonfinite=True)
        opt.step()
        schedule.step()
        if i in (1, steps) or i % 200 == 0:
            history.append(dict(step=i, loss=round(value.item(), 6), seconds=round(monotonic()-start, 2)))
            print(name, history[-1], flush=True)
    check()
    if source:
        save(net, dst, meta["threshold"])
    else:
        with dst.open("xb") as f:
            torch.save(dict(schema=SCHEMA, model=net.state_dict(), history_sha256=h.hexdigest()), f)
    stats = dict(checkpoint=dst.name, sha256=digest(dst), seed=seed, batch=len(rows), steps=steps,
                 parent=BASE[source], parent_sha256=meta["sha256"], parameters=sum(p.numel() for p in params),
                 row_sha256=h.hexdigest(), sources=files, history=history, threshold=meta.get("threshold"),
                 scope="Two separately initialized readers share underlying scenes and full labels. No dialogue evaluation input.")
    with report(name).open("x", encoding="utf8") as f:
        json.dump(stats, f, indent=2)
        f.write("\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("source", "question"))
    parser.add_argument("tag")
    parser.add_argument("--seed", type=int, default=91722)
    parser.add_argument("--steps", type=int, default=1900)
    torch.set_num_threads(1)
    train(**vars(parser.parse_args()))

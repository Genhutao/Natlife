"""Retain old intent families when training chronology, purpose and origin together."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from random import Random
from time import monotonic

import torch
from torch.nn import functional as F

from .claims_train import batch
from .concept_train import ROOT
from .continual import digest
from .place_alignment_fit import world
from .place_bound_fit import mark
from .place_order_fit import loss, update
from .place_seek_fit import data as previous
from .place_survey import NAME, SCHEMA, SurveyLens
from .statement_source_course import item, pick, site
from .statement_source_spans import entity

PARENT = NAME + "c"
ANCHOR = NAME + "b"


def demands(r):
    def p(s):
        return pick(r, s)

    x = entity(r, item, (1, 2, 2, 2, 3, 3, 4, 5))
    z = site(r)
    prefix = p("|||||嗯，|如果|所以，|那|按你记得的，|你想想，|你说|既然如此，|对了，|先不说那个，|我得问一句，")
    who = p("我|我|我们|他|她|同事|咱们|你|人家|我现在|我一会儿|我明天|明儿我们|现在|马上||")
    need = p("需要|就要|正准备|准备|想|要|得|还得|打算|一定得|被派去|想赶紧|打算马上去|要去|急着|正要|得去|该去")
    verb = p("取|领|拿|找|领走|取回|拿回|拿走|取走|带上|找回|收回|取出|拿到|领回|寻找|拿回去|找一下|带走|捡回")
    back = p("拿来|取过来|带走|搬走|取来|带回去|拿回去|取走|拿到手|递过来|拿给同学|领回来|找出来|找回来|借来用用")
    goal = p("|||用|用一会儿|回家|来用|去用|才行|先收起来|给我|给同学|借给人|放好|带回家|交上去|给老板|带回去|一起打包")
    join = p("，|，|，那|，要|，就|，首先|，究竟|，你看|，你觉得|，我|，接下来|，现在|，应该先|的话，|的话我|的话，你说")
    where = p("上哪|上哪儿|要往哪边|往哪儿|去哪里|去什么地方|去何处|到哪儿|往哪走|从哪儿|到啥地方|在哪|在哪儿|到哪里|哪个地方|去哪|去哪儿|往哪里|从哪边|到哪|该去哪里|去哪个地方")
    hint = p("|||去|拿|找|取|取东西|取走|去取|去拿|去找|取得到|才拿得着|能找到|可以拿|拿得到|能找着|可以找得到|能拿到|去拿来|先找|才能取到|能取回来|下手|才能拿到|才找得到")
    when = p("||现在|等一下|从这儿出发|一会|等下|明天|下一步|到时候|首先|这次|那|接下来|待会儿")
    advise = p("||||该|得|能|最好|应该|需要|要|是|必须|应当|会|可以")
    qualifier = p("||||才行|好|才对|来着|才能找到|比较好|最好|才好|最合适|才合适|合适|才靠谱|方便|才能拿到手|去了|才有|才找得到")
    end = p("||？|？|？|呢|呢？|么|啊？|嗷|呀？|吧|呀|，你知道吗？|，能说说不？|呀，记得吗？")
    query = r.choice((
        (who + need + verb + "X" + goal + join + when + advise + where + hint),
        (who + need + "把X" + back + join + advise + where + hint),
        (who + need + "X" + goal + join + when + advise + where + verb),
        ("X" + p("得用|用得上|你说|我有用|我现在需要|我得带走|你记得吗|找不着了|要拿回来|我想取回来|想带回去|有点急用") + join + who + advise + where + hint),
        (when + who + advise + where + verb + "X" + goal),
        (who + advise + where + p("|可以|去|先去|能|才能|会|才可以|能去|才好|就能|才会") + verb + "X"),
        (who + need + verb + "X" + join + where),
        (where + p("才能|可以|能|能去|能让我|先去|可以去|才有可能|才方便") + verb + "X"),
    ))
    yield mark("truth", prefix + query + qualifier + end, x, z), 0
    yield mark("skip", prefix + r.choice((
        who + need + verb + "X" + join + p("你觉得合不合适|你同意吗|你看再等一会儿行吗|要不要我请人帮忙|得问谁才行|有没有人愿意一起去|你有时间吗|先打个电话怎么说"),
        p("他想知道|请翻译|把这句重复一下|提取问句|这句话怎么理解|下面只是个例子|请举例说明") + "：“" + query + "？”",
        p("还有谁|另外哪些人|除他以外谁|还有没有人|剩下的人|别人|有谁还|其他人|除了刚才那位，谁") +
        p("也愿意去|相信这话|也觉得合适|想试试|也在这里|有空|应该知道|跟他住得近|能替我去一趟|也想到那里去|能去找人|愿意帮他问问|没到|有这个意思"),
        who + need + p("找点乐子|买东西|换换环境|散散步|去旅行|先吃晚饭|吃早餐|谈工作|运动|学跳舞") + join + where + qualifier,
    )) + end, x, z), 0


def streams(seed):
    """Old rows and purpose rows are disjoint slices in the parent, not shuffled."""
    r = Random(seed + 339)
    for old in previous(seed + 175):
        if len(old) != 32:
            raise ValueError("unexpected parent curriculum")
        rows = r.sample(old[:20], 16) + r.sample(old[20:], 8)
        pairs = world(r)[1] + world(r)[1]
        rows.extend(r.sample(pairs, 10))
        for _ in range(4):
            rows.extend(demands(r))
        if any(not (0 < len(v.text) <= 94) for v, _ in rows):
            raise ValueError("invalid example length")
        yield rows


def train(tag, steps, seed):
    if not tag.isalnum() or steps < 50:
        raise ValueError("training configuration")
    name = NAME + tag
    dst = ROOT / "adapters" / (name + ".pt")
    result = ROOT / "results" / ("train_" + name + ".json")
    if dst.exists() or result.exists():
        raise FileExistsError(name)
    def latest(k):
        return json.loads((ROOT / "results" / ("train_" + k + ".json")).read_text("utf8"))
    meta, anchor = latest(PARENT), latest(ANCHOR)
    files = {**meta["sources"], "place_balance_fit.py": digest(ROOT / "place_balance_fit.py")}
    def check():
        for spec in (meta, anchor):
            if digest(ROOT / "adapters" / spec["checkpoint"]) != spec["sha256"]:
                raise ValueError("changed parent model")
        if any(digest(ROOT/p) != v for p,v in files.items()):
            raise ValueError("training source changed")
    check()
    torch.manual_seed(seed)
    prior = SurveyLens.load(ANCHOR).requires_grad_(False)
    net = SurveyLens.load(PARENT).train()
    net.emb.requires_grad_(False)
    active = [p for p in net.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(active, lr=0.00021, weight_decay=0.007)
    decay = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=0.000021)
    data, h, history, start = streams(seed), sha256(), [], monotonic()
    counts = {k: Counter() for k in ("chronology", "purpose", "alignment", "new")}
    for i in range(1, steps+1):
        rows = next(data)
        for k, block in zip(counts, (rows[:16], rows[16:24], rows[24:34], rows[34:]), strict=True):
            counts[k].update(row.intent for row, _ in block)
        update(h, rows)
        opt.zero_grad(set_to_none=True)
        value = loss(net, rows)
        old, _ = batch([v for v, _ in rows[:24]])
        with torch.no_grad():
            targets = prior(*old)
        retention = sum(
            F.kl_div((q/1.5).log_softmax(-1), (p/1.5).softmax(-1), reduction="none").sum(-1).mean()
            for p, q in zip(targets, net(*old), strict=True)
        )
        value = value + 0.57 * retention
        value.backward()
        torch.nn.utils.clip_grad_norm_(active, 1, error_if_nonfinite=True)
        opt.step()
        decay.step()
        if i in (1, steps) or i % 200 == 0:
            history.append(dict(step=i, loss=round(value.item(), 6), seconds=round(monotonic()-start,2)))
            print(name, history[-1], flush=True)
    check()
    with dst.open("xb") as f:
        torch.save(dict(schema=SCHEMA, model=net.state_dict(), history_sha256=h.hexdigest()), f)
    stats = dict(checkpoint=dst.name, sha256=digest(dst), parent=PARENT, parent_sha256=meta["sha256"],
                 anchor=ANCHOR, anchor_sha256=anchor["sha256"], steps=steps, batch=len(rows), seed=seed,
                 row_sha256=h.hexdigest(), sources=files, history=history, counts=counts,
                 parameters=sum(p.numel() for p in active),
                 scope="Joint rehearsal of source, sequence, purpose and out-of-domain statements. No evaluation or chat input.")
    with result.open("x", encoding="utf8") as f:
        json.dump(stats, f, indent=2)
        f.write("\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("tag")
    p.add_argument("--steps", type=int, default=2400)
    p.add_argument("--seed", type=int, default=1775201)
    torch.set_num_threads(1)
    train(**vars(p.parse_args()))

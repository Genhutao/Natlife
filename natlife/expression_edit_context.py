"""Counterexamples: dates, quantities and quotations that follow an arithmetic problem."""

import json
from collections import Counter
from pathlib import Path
from random import Random

import torch
from torch.nn import functional as F

from .expression import LIMIT, token
from .expression_edit import NAME as PARENT
from .expression_edit import SCHEMA, Editor
from .expression_edit_fit import ROOT, assess, digest, pack
from .expression_edit_lessons import sample
from .reference_probes import TASK_DEV

NAME = "n1_expression_edit_context"


def lesson(r):
    if r.random() < 0.61:
        return sample(r)
    p = lambda s: r.choice(s.split("|"))
    h = p(
        "|||||||好，那|还是|等等，|那就|接下来|改一下，|算了，|现在|请你|你可以|你要不|我想|我说|换个话题，|我打算|前几天|后来|那|今天|继续|好吧，|昨天|那还是|明天|那我们|你帮忙|我们|这次|对了，"
    )
    e = p("|||||||啊|呀|喵|喔|呢|呢？|？|。|！|吧|试试|怎么样|好不好|啦|行吗|还行吧|好了")
    num = p(
        "三|五|一|二|四|十|六|七|八|九|十五|二十|十一|一个|两|一百|一千|半|1|3|4|5|7|9|2|11|20|30|200"
    )
    change = p(
        "换成|改成|改成|改为|换到|换成|改到|改一下|换为|就改成|替换成|换作|换一下|安排在|这次改为|定在|改作"
    )
    op = p("加|减|加上|除以|乘|乘以|减去|+|-|×|/|*|÷")
    day = p(
        "周|下周|周|本周|礼拜|星期|下个星期|下星期|周|上周|下礼拜|这周|每周|晚上|明天|中午|下午|明晚|今天|明早|上午"
    )
    seg = p("继续|然后|再|再接着|接着|接着再|下面|马上|接着来|接下去|刚刚那个")
    obj = p(
        "个鸡蛋|鸡蛋|只鸡|个苹果|名同学|人|位|只猫|公里|杯牛奶|个小朋友|斤|克|千克|块钱|元|天|年|分钟|小时|个月|周|秒|路车|条鱼|位客人|个例子|张票|个菜|点|月|只|个朋友|个人|位同学|分|个问题|句话|件衣服|名|号|岁|项任务"
    )
    move = (
        p("把|把刚才的|把这个|把之前的|我把|将|把那一项|把前面那个|把原来那个|把这道题的|我们把")
        + op
        + change
        + op
    )
    tell = p(
        "你说|你刚才说|你是说|你说过|他说|她说|你刚刚说|你不是说|刚才是|听说|他问|她觉得|我在问|我们说过|你说的是|她说过|我只是说过|我没让你|别真的|你能复述|请你重复|你听我说|复述|重复|她有没有说过|如果我说|你还记得我说过|翻译这句话"
    )
    t = (
        h
        + r.choice(
            [
                change
                + day
                + p("一|二|三|四|五|六|日|天|七|八|九|十|十二")
                + p("|||吧|点|晚上|上午|去|下午|中午|早上"),
                change + num + obj,
                seg + op + num + obj,
                change + day + num + "点",
                tell
                + p("|||：|“|，")
                + r.choice([move, seg + op + num, change + op + num])
                + p("||”|这句话|是什么意思|这几个字|了吗|呢|了吗|对吗|了吗？|是吧|有没有"),
                change
                + p(
                    "周日|周末|第二天|小五|白天|二号|下个月|下周|明天|周天|三天后|第三名|小猫|林一|阿七|五一|一一|下一次|下一题|下一个人|不是这个名字|明早|周六下午|星期天|一会儿|星期一|下次|十一月|过两天|三点半|下周二|第二题|七点半|早上八点|第二条|今天中午|一天后|我们自己来|下礼拜五"
                ),
            ]
        )
        + e
    )
    if len(t) > LIMIT:
        return sample(r)
    return t, "other", "inherit", ("out",) * len(t)


def run(seed=538042, steps=1630):
    torch.manual_seed(seed)
    torch.set_num_threads(2)
    dst = ROOT / "adapters" / (NAME + ".pt")
    report = ROOT / "results" / ("train_" + NAME + ".json")
    if dst.exists() or report.exists():
        raise FileExistsError(dst)
    r = Random(seed)
    excluded = set(TASK_DEV) | {
        "改成周五",
        "你说把乘改成除",
        "接着加五个鸡蛋",
        "换成星期天",
        "改成乘四",
        "改成加五",
        "再加5再乘2",
    }
    rows = {}
    while len(rows) < 38536:
        v = lesson(r)
        if v[0] not in excluded:
            rows[tuple(map(token, v[0]))] = v
    vs = list(rows.values())
    r.shuffle(vs)
    old = Editor.load(PARENT)
    extras = sorted({token(c) for t, *_ in vs[1536:] for c in t} - old.vocab.keys())
    vocab = old.vocab.copy()
    for k in extras:
        vocab[k] = len(vocab) + 2
    m = Editor(vocab)
    with torch.no_grad():
        m.load_state_dict(
            {k: v for k, v in old.state_dict().items() if not k.startswith("emb.")}, strict=False
        )
        m.emb.weight[: len(old.emb.weight)].copy_(old.emb.weight)
    val = pack(m, vs[:1536])
    train = sorted(vs[1536:], key=lambda x: len(x[0]))
    x, a, b, y = pack(m, train)
    opt = torch.optim.AdamW(m.parameters(), lr=0.0014)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=0.00015)
    stats = []
    for s in range(1, steps + 1):
        lo = r.randrange(len(x) - 1100)
        if r.random() < 0.1:
            lo = r.choice([0, len(x) - 1100])
        ids = lo + torch.randint(1100, (72,))
        width = int(x[lo + 1099].ne(0).sum())
        z = x[ids, :width]
        preds = m(z.masked_fill((torch.rand(z.shape) < 0.009) & z.ne(0), 1))
        group = a[ids].ne(0).float()
        loss = (
            F.cross_entropy(preds[0], a[ids])
            + (group * F.cross_entropy(preds[1], b[ids], reduction="none")).mean()
            + 3.0 * F.cross_entropy(preds[2], y[ids, :width], ignore_index=-1)
        )
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        sch.step()
        if s % 400 == 0 or s == steps:
            rec = dict(step=s, **assess(m, val))
            stats.append(rec)
            print(rec, flush=True)
    with dst.open("xb") as f:
        torch.save(dict(model=m.state_dict(), schema=SCHEMA, vocab=m.vocab), f)
    record = dict(
        seed=seed,
        steps=steps,
        training=len(train),
        validation=len(vs) - len(train),
        action=Counter(v[1] for v in train),
        parent=digest(ROOT / "adapters" / (PARENT + ".pt")),
        parameters=sum(p.numel() for p in m.parameters()),
        sha256=digest(dst),
        scope="Disjoint encoded inputs in this replay only. Validation may overlap prior curricula.",
        history=stats,
        source={
            f: digest(ROOT / f)
            for f in [
                Path(__file__).name,
                "expression_edit_fit.py",
                "expression_edit_lessons.py",
                "expression_edit.py",
            ]
        },
    )
    with report.open("x", encoding="utf8") as f:
        f.write(json.dumps(record, indent=2) + "\n")


if __name__ == "__main__":
    run()

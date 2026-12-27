"""Teach spatial boundaries jointly across speakers and modalities.

Two people can refer to the same proposition. An independent inspection
can disagree. Keep the spatial relation in the value and a verifier in
its own role. No speech recognition or repair rules at inference.
"""

import argparse
import json
from dataclasses import asdict
from hashlib import sha256
from random import Random
from time import monotonic

import torch

from .statement_source import ROOT, StatementReader
from .statement_source_course import Example, pick, site
from .statement_source_motion import OUT as PARENT
from .statement_source_motion import cohort
from .statement_source_refine import _speaker
from .statement_source_spans import entity, original
from .statement_source_train import digest, objective, save
from .statement_source_transfer import thing

NAME = "statement_source_spatial"
SEED = 371143
RELATIONS = (
    ("里", "外"), ("里面", "外面"), ("上面", "下面"), ("左边", "右边"),
    ("前面", "后面"), ("旁边", "对面"), ("左侧", "右侧"), ("上", "下"),
)
CONTAINERS = "箱|包|柜|盒|瓶|袋|桶|筐|船|篮|箱子|口袋|柜子|盒子|冰柜|储物柜|手提箱|竹筐|鞋盒|布袋|抽屉|书包|单车|旅行袋|大厅|屋子|车厢|背囊|饭盒|药箱|店铺|画室|口袋|院子|衣柜"


def contrast(r):
    def p(s):
        return pick(r, s)

    item = entity(r, thing)
    one, two = [entity(r, _speaker, (2, 2, 3, 4)) for _ in range(2)]
    if one == two:
        two += p("姐|叔|哥|师傅")
    root = p(CONTAINERS) if r.random() < 0.64 else entity(r, site, (1, 1, 2, 2, 2, 3, 4))
    a, b = r.choice(RELATIONS)
    if r.random() < 0.5:
        a, b = b, a
    if r.random() < 0.28:
        a = ""
    return item, one, two, root + a, root + b


def inspections(r):
    def p(t):
        return pick(r, t)

    item, first, second, loc, alternate = contrast(r)
    check = (
        "A" + p("亲自|本人|亲眼||特意|刚刚|自己|自己又|专程|刚才|又|还专门|已经")
        + p("去|过去|跑去|到现场|到那儿|到那里|回去|仔细|亲自去|重新|")
        + p("看|看了看|查看|看清楚|瞄|检查|确认|瞧了瞧|看见|核验|查验|看一眼|核查|找|实地查看|翻找|找过|瞅|检查过|查|搜|瞧|核实|核对|亲眼看")
        + p("过|了|过了||了一下|了一遍|过一遍|了一眼")
        + p("，|，|，|。|，看到|，果然|，发现|，确定|，确认|，实际上|，说实话|，其实")
    )
    who = r.choice(("我", "我", "我", first, second))
    motion = p("在|在|在|就在|搁在|落在|放到了|被放在|摆在|丢在|还在|留在|确实在|原来在|塞在|藏在|放在|现在在|一直在")
    prop = "X" + motion + "P"
    for j, speaker in enumerate((first, second, who, first)):
        ex = Example()
        ex.add(p("|||||||之前|今天|昨天|其他人走了之后，|后来|对了，|到后来，|刚才|其实|刚刚|说起来，"))
        if j < 2:
            ex.emit("hearsay", p("S说|S说|S说|听S讲|S说，|S告诉我|S跟我说|据S说，|S讲|听S说|S提到|S还说|S指出") + prop, source=speaker, x=item, p=loc)
        elif j == 2:
            ex.emit("verified", check + prop, a=speaker, x=item, p=alternate)
        else:
            # Contrasts: do not treat contemplated checks, quoted exercises
            # or questions about the same entities as completed inspections.
            raw = prop.replace("X", item).replace("P", loc)
            if r.random() < 0.45:
                ex.emit("hearsay", "S说" + prop, source=speaker, x=item, p=alternate)
            else:
                ex.add(r.choice((
                    p("谁说过|有没有人说|你说|谁最早提到|他是不是说过|能确定|请问谁查过") + raw + p("？|吗|呀"),
                    p("把下句读出来|重复这句话|作为台词念|用法语怎么说|翻译") + "：“" + raw + "”。",
                    p("等我去看看|明天再确认|我想去查清楚|要是有人去瞧了") + "，" + raw + p("吗？|这事才知道。|也说不定。"),
                )))
        ex.add(p("|||||。|。|哦。|！|呢|啊"))
        yield ex


def batches(seed, width):
    if width < 16:
        raise ValueError("need replay and new contrasts")
    r = Random(seed)
    while True:
        material = [e for _ in range(width // 10) for e in inspections(r)]
        material.extend(cohort(r))
        material.extend(original(r) for _ in range(width - len(material)))
        r.shuffle(material)
        yield material


def update(h, row):
    for ex in row:
        h.update((json.dumps(asdict(ex), sort_keys=True, ensure_ascii=False) + "\n").encode())


def train(steps, seed, batch, tag):
    if not tag.isalnum() or steps < 10:
        raise ValueError("invalid settings")
    name = NAME + tag
    checkpoint = ROOT / "adapters" / (name + ".pt")
    report = ROOT / "results" / (name + "_train.json")
    if checkpoint.exists() or report.exists():
        raise FileExistsError(name)
    meta = json.loads((ROOT / "results" / (PARENT.stem + "_train.json")).read_text("utf8"))
    if digest(PARENT) != meta["sha256"] or any(digest(ROOT / p) != h for p, h in meta["sources"].items()):
        raise ValueError("unexpected source model")
    extra = ("statement_source_spatial.py", "statement_source_motion.py", "statement_source_train.py")
    files = {**meta["sources"], **{p: digest(ROOT / p) for p in extra}}
    torch.manual_seed(seed)
    model = StatementReader.load(PARENT).model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=0.00032, weight_decay=0.008)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=0.00004)
    data = batches(seed, batch)
    h = sha256()
    start = monotonic()
    history = []
    for i in range(1, steps + 1):
        rows = next(data)
        update(h, rows)
        opt.zero_grad(set_to_none=True)
        value, _, _ = objective(model, rows, replace=0.047)
        value.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5, error_if_nonfinite=True)
        opt.step()
        schedule.step()
        if i == 1 or i % 240 == 0 or i == steps:
            history.append(dict(step=i, loss=round(float(value.detach()), 6), elapsed=round(monotonic() - start, 2)))
            print(name, history[-1], flush=True)
    if digest(PARENT) != meta["sha256"] or any(digest(ROOT / p) != k for p, k in files.items()):
        raise ValueError("source changed")
    save(model, checkpoint, meta["threshold"])
    outcome = dict(
        steps=steps, batch=batch, seed=seed, history=history, checkpoint=checkpoint.name,
        sha256=digest(checkpoint), sources=files, parent=PARENT.name, parent_sha256=meta["sha256"],
        row_sha256=h.hexdigest(), threshold=meta["threshold"],
        parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
        scope="Synthetic speaker invariance and contrasting spatial relations, only the current statement.",
    )
    with report.open("x", encoding="utf8") as f:
        json.dump(outcome, f, indent=2)
        f.write("\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("tag")
    p.add_argument("--steps", type=int, default=2400)
    p.add_argument("--batch", type=int, default=20)
    p.add_argument("--seed", type=int, default=SEED)
    torch.set_num_threads(1)
    train(**vars(p.parse_args()))

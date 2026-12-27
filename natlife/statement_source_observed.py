"""Fine tune testimony boundaries. Each quartet keeps names and values fixed.

The only input to the network is one new statement. The object is moved
across an observation, a report, a second observation and a near miss.
"""

import argparse
import json
from hashlib import sha256
from random import Random
from time import monotonic

import torch

from .statement_source import ROOT, StatementReader
from .statement_source_course import Example, pick, site
from .statement_source_spans import entity
from .statement_source_spatial import batches as replay
from .statement_source_spatial import contrast, update
from .statement_source_train import digest, objective, save

PARENT = "statement_source_spatiala"
NAME = "statement_source_observed"


def observations(r):
    def p(words):
        return pick(r, words)

    x, a, b, quoted, alt = contrast(r)
    observer = r.choice(("我", "我", "我", "我们", b))
    current = entity(r, site, (2, 2, 3, 3, 4, 5))
    start = p("|||||昨天|当时|刚才|刚刚|早些时候|上次|今早|后来|我记得，|其实，|好，")
    end = p("|||啊|。|。|呢|！|啦|。")
    marker = p("亲眼|的确|当场|又|当时|刚才|确实|还|刚刚|自己|无意中|亲自|亲身|刚|")
    perception = p("看见|看到|见到|见着|瞧见|瞧着|瞧到|瞄见|瞅到|瞥见|发现|目睹|瞅着|留意到|注意到|确认|看到过|见过|瞧见过|看见了|瞧见了|观察到")
    inspect = p("亲自|特意|专门|自己|专程|又|刚才|随后|今天|") + p("去|跑去|到现场|过去|回去|在现场|到那边|") + p("找|查|确认|瞧|看|找找|核实|打量|核对|看清|细看|查看|查验|检查|看了看") + p("了一圈，|过，|过了，|了下，|了一下，|过一回，|了一眼，|了一遍，|了，|以后发现|完了，|过之后发现")
    motion = p("在|在|在|就在|还在|一直在|就放在|确实在|摆在|留在|正好在|搁在|落在|被放在|被留在|放在|被搁在")
    core = "X" + motion + "P"
    report = p("S说|S说|S说过|S讲|S提到|听S讲|听S说|据S说|S倒是说|S又说|S告诉我|S也说|S后来提起|S也提到")
    for label, form, where in (
        ("verified", "A" + marker + perception + p("||||，|，|了，|，原来") + core, current),
        ("hearsay", report + core, quoted),
        ("verified", "A" + inspect + core, alt),
    ):
        row = Example()
        row.add(start)
        row.emit(label, form, x=x, a=observer, p=where, source=a)
        row.add(end)
        yield row
    negative = Example()
    prop = core.replace("X", x).replace("P", current)
    negative.add(r.choice((
        p("我并没有看到|我没瞧见|谁能保证|要是我看到|要是我真的看到|我想确认|能帮我看看|你有没有看到") + prop + p("吗？|？|这事。"),
        p("请翻译|抄一下|请朗读|照念|对白练习|帮我看看这句话是否通顺") + "：“" + observer + marker + perception + prop + "。”",
        p("不是说|有谁说过|真有人确认|什么时候说过|谁看到|他有没有看到") + prop + "？",
    )))
    yield negative


def batches(seed, width):
    if width < 16:
        raise ValueError("retention needs at least two groups of original lessons")
    r = Random(seed + 927)
    for old in replay(seed, width):
        rows = old[8:] + list(observations(r)) + list(observations(r))
        r.shuffle(rows)
        yield rows


def provenance():
    meta = json.loads((ROOT / "results" / (PARENT + "_train.json")).read_text("utf8"))
    path = ROOT / "adapters" / meta["checkpoint"]
    files = {**meta["sources"], "statement_source_observed.py": digest(ROOT / "statement_source_observed.py")}
    if digest(path) != meta["sha256"] or any(digest(ROOT / file) != h for file, h in files.items()):
        raise ValueError("unverified parent")
    return meta, path, files


def train(tag, steps, seed, batch):
    if not tag.isalnum() or steps < 10:
        raise ValueError("invalid run")
    name = NAME + tag
    dst = ROOT / "adapters" / (name + ".pt")
    report = ROOT / "results" / (name + "_train.json")
    if dst.exists() or report.exists():
        raise FileExistsError(name)
    meta, path, files = provenance()
    torch.manual_seed(seed)
    net = StatementReader.load(path).model.train()
    opt = torch.optim.AdamW(net.parameters(), lr=0.00025, weight_decay=0.008)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=0.000028)
    stream, h, start = batches(seed, batch), sha256(), monotonic()
    history = []
    for step in range(1, steps + 1):
        rows = next(stream)
        update(h, rows)
        opt.zero_grad(set_to_none=True)
        loss, _, _ = objective(net, rows, replace=0.035)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.5, error_if_nonfinite=True)
        opt.step()
        schedule.step()
        if step == 1 or step % 200 == 0 or step == steps:
            history.append(dict(step=step, loss=round(float(loss.detach()), 6), elapsed=round(monotonic() - start, 2)))
            print(name, history[-1], flush=True)
    if provenance() != (meta, path, files):
        raise ValueError("inputs changed")
    save(net, dst, meta["threshold"])
    result = dict(
        checkpoint=dst.name, sha256=digest(dst), seed=seed, batch=batch, steps=steps, history=history,
        threshold=meta["threshold"], parent=path.name, parent_sha256=meta["sha256"], sources=files,
        row_sha256=h.hexdigest(), parameters=sum(x.numel() for x in net.parameters() if x.requires_grad),
        scope="Current statement only. Synthetic observation, testimony, language material, question and negative pairs.",
    )
    with report.open("x", encoding="utf8") as f:
        json.dump(result, f, indent=2)
        f.write("\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("tag")
    p.add_argument("--steps", type=int, default=2000)
    p.add_argument("--seed", type=int, default=491803)
    p.add_argument("--batch", type=int, default=24)
    torch.set_num_threads(1)
    train(**vars(p.parse_args()))

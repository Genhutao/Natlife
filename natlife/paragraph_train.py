"""Supervise retrieval, exact spans, all necessary supports and abstention jointly."""

import argparse
import json
import random
import sqlite3
import time
from pathlib import Path

import torch
from torch.nn import functional as F

from .concept_train import ROOT
from .continual import digest
from .meaning_train import lesson as small_utterance
from .paragraph import WIDTH, BlockReader, blocks
from .studio_collect import HOME
from .studio_train import split_for
from .synthetic_long import build
from .timeline import batch_text, symbols

# Training-side transformations only. Natural wording and synthetic variants share targets.
RESHAPE = {
    "belief": [
        "转述的尽头，那位相信这个说法的是谁|谁是最里层的那个人|说了一圈，到底哪个人有那样的想法|谁是最后那个以为东西还在原处的人|转述中持有看法的人叫什么",
        "当事人以为东西在哪|那人相信它在哪儿|转述里的地方叫什么|问的是听说的位置|按他原本的看法东西在哪|他认为还在什么地方|被转述的那个人一直以为在哪里",
        "实际存放点是哪儿|事实到底如何|什么地方才是真的|后来核实过的地点呢|确认过后具体是哪里|实物到底放哪了",
    ],
    "route": [
        "我应该去哪儿取回东西|如今行李在哪里|要拿回来现在该去哪个地方|最后去了哪个地方|实际放在什么地方|那件东西到底在哪儿|现在拿回它要到哪找",
        "谁负责带着它|谁替我看着这个东西呢|我该找谁拿|东西在谁手上|拿东西的人叫什么|谁在保管|归谁看管",
        "最先到哪儿|之前第一个去的地点呢|最初到了哪里|第一次到过的地方|那个人开始在哪儿|最早的落脚点在哪里",
    ],
    "scope": [
        "原主人是谁|那个把东西借出去的人是谁|谁最初把东西借给别人的|物品的所有者呢|最后还给谁了|最一开始归谁",
        "谁还了东西|真正拿到手的是谁|实际借到的人叫啥|开始是谁借来的|谁实际借用过它|真正还回去的是谁",
        "最后问过没拿到的人叫什么|借用请求没成功的是谁|是谁想借却没借到|谁最后问了借东西的事|白问了的是谁",
    ],
    "counterfactual": [
        "假设条件满足，该送到哪里|按预案的目的地呢|如果真下了雨呢|原计划说下雨去哪儿|只按雨天的设想回答|假如真的下雨要送到哪儿",
        "实际上送到了哪儿|真实去向呢|后来去了哪里|晴天的真实结果是哪个地方|真正的目的地在哪里|实际上最后去了哪里",
        "原来放哪儿的|开始寄存在哪里|最初在哪里|一开始东西存在哪儿|搬动前寄放在什么地方",
    ],
    "revision": [
        "第一次移动后的地点是哪里|最早那次挪去什么地方|第一次变动后的位置|头一回搬到了哪儿|刚挪过一次的时候在哪",
        "最终地点呢|按实际情况最后在哪里|现在搁哪|到底最后移到哪儿去了|后一次挪到的地方是哪儿|现在去哪儿拿",
        "哪条地名写错了|说错的位置叫什么|写成哪个地方是笔误|被划掉的地点呢|之前记错的地点是哪个",
    ],
}


def teacher_sources():
    db = sqlite3.connect((HOME / "usage.sqlite3").resolve().as_uri() + "?mode=ro", uri=True, timeout=15)
    rows = []
    try:
        for serial, seed, payload in db.execute(
            "select serial,seed,payload from accepted where version='long2' and serial<220 order by serial"
        ):
            if split_for(json.loads(payload)) == "train":
                rows.append((serial, seed))
    finally:
        db.close()
    return rows


def expand(scene, q):
    paragraphs = []
    refs = []
    answer = None
    for i, line in enumerate(scene["lines"]):
        parts = blocks(line)
        if i in q["sources"]:
            loc = next((j for j, s in enumerate(parts) if q["expected"] in s), None)
            if loc is None:
                refs.append(len(paragraphs))
            else:
                refs.append(len(paragraphs) + loc)
                answer = len(paragraphs) + loc
        paragraphs.extend(parts)
    if answer is None:
        raise ValueError("missing span")
    return paragraphs, refs, answer


def choose(rng, text):
    return rng.choice(text.split("|"))


def example(r, teachers, n=9, noise=()):
    if teachers and r.random() < 0.29:
        i, seed = r.choice(teachers)
        g = build(i, seed)
    else:
        g = build(5 * r.randint(0, 4), r.randrange(1, 10**9))
    j = r.randrange(3)
    qa = g["questions"][j]
    lines, refs, answer = expand(g, qa)
    task = g["kind"]
    q = qa["q"] if r.random() < 0.5 else choose(r, RESHAPE[task][j]) + choose(r, "？|。|呢|呀|||")
    if r.random() < 0.3:
        q = (
            choose(
                r,
                "那|你告诉我，|所以|请问|照上面说的，|再问一句|按材料来看，|我问的是|那你说说|仔细读完，|我想知道",
            )
            + q
        )
    keep = sorted(set(refs))
    other = [i for i in range(len(lines)) if i not in keep]
    r.shuffle(other)
    keep = sorted(keep + other[: n - len(keep)])
    selected = [lines[i] for i in keep]
    support = [keep.index(i) for i in refs]
    ans = keep.index(answer)
    slot = selected[ans].find(qa["expected"])
    a = 1 + len(tuple(symbols(selected[ans][:slot])))
    b = a + len(tuple(symbols(qa["expected"]))) - 1
    ok, reading = 1, 1
    p = r.random()
    if p < 0.18:
        # Delete a required edge. The rest of the material remains intact.
        missing = r.choice(support)
        if noise:
            selected[missing] = r.choice(noise)
        else:
            selected.pop(missing)
        ok = 0
        support = []
    elif p < 0.30:
        q = small_utterance(r)[0]
        ok = reading = 0
        support = []
    if len(selected) < n:
        selected += [r.choice(noise) if noise else "" for _ in range(n - len(selected))]
    return selected, q, ans, a, b, ok, reading, support


def pack(rows):
    b = len(rows)
    n = len(rows[0][0])
    lines, questions, slots, start, end, answerable, reading, refs = zip(*rows, strict=True)
    ids, _ = batch_text([x if x else "。" for group in lines for x in group])
    ids = ids.reshape(b, n, -1)
    real = torch.tensor([[bool(x) for x in group] for group in lines])
    ids[~real] = 0
    labels = torch.tensor(list(zip(answerable, reading, strict=True)), dtype=torch.float)
    bits = torch.zeros(b, n)
    for i, cites in enumerate(refs):
        bits[i, cites] = 1
    return (
        ids,
        batch_text(questions)[0],
        labels,
        bits,
        torch.tensor(slots),
        torch.tensor(start),
        torch.tensor(end),
    )


def loss_fn(net, rows):
    ids, q, labels, bits, target, a, b = pack(rows)
    exists = labels[:, 0].bool()
    valid = ids[:, :, 0] > 0
    live = torch.arange(len(rows))[exists]
    if not exists.any():
        raise ValueError("positive target missing")
    decision, steps, tokens = net(ids, q)
    gate = F.binary_cross_entropy_with_logits(decision, labels)
    path = F.binary_cross_entropy_with_logits(
        steps[:, :, 1][valid], bits[valid], pos_weight=bits.new_tensor(2.0)
    )
    point = F.cross_entropy(steps[exists, :, 0], target[exists])
    focus = tokens[live, target[exists]]
    span = F.cross_entropy(focus[:, :, 0], a[exists]) + F.cross_entropy(focus[:, :, 1], b[exists])
    hit = (
        (
            (steps[exists, :, 0].argmax(1) == target[exists])
            & (focus[:, :, 0].argmax(1) == a[exists])
            & (focus[:, :, 1].argmax(1) == b[exists])
        )
        .float()
        .mean()
    )
    return gate + path + 0.75 * point + 0.56 * span, hit.item()


def train(steps=8400, name="n1_paragraph", seed=448939):
    r = random.Random(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(2)
    net = BlockReader.warm()
    sources = teacher_sources()
    if not sources:
        raise RuntimeError("no accepted long examples")
    opt = torch.optim.AdamW(net.parameters(), lr=0.00165)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=0.00011)
    stats = dict(
        source=digest(Path(__file__)),
        model_source=digest(ROOT / "paragraph.py"),
        parent=digest(ROOT / "adapters/n1_sprout_clues.pt"),
        verified_scenes=sources,
        seed=seed,
        steps=steps,
        log=[],
    )
    t = time.monotonic()
    hit = 0
    for i in range(1, steps + 1):
        rows = [example(r, sources) for _ in range(10)]
        if not any(x[5] for x in rows):
            continue
        loss, right = loss_fn(net, rows)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        if i == 1:
            stats["connected"] = sum(x.numel() for x in net.parameters() if x.grad is not None)
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        sch.step()
        hit += right
        if i % 300 == 0 or i in (1, steps):
            row = dict(
                step=i,
                loss=round(loss.item(), 5),
                seconds=round(time.monotonic() - t, 1),
                recent_span=round(hit / (i - (stats["log"][-1]["step"] if stats["log"] else 0)), 4),
            )
            hit = 0
            print(row, flush=True)
            stats["log"].append(row)
        if i in (3000, steps):
            path = ROOT / "adapters" / (name + (".pt" if i == steps else "_early.pt"))
            part = path.with_suffix(".part")
            torch.save(dict(width=WIDTH, model=net.state_dict()), part)
            part.replace(path)
    stats.update(sha256=digest(path))
    (ROOT / "results" / ("train_" + name + ".json")).write_text(
        json.dumps(stats, indent=2) + "\n", encoding="utf8"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=8400)
    args = parser.parse_args()
    train(args.steps)

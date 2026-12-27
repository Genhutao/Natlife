"""Jointly learn object and reported value pointers for competing sources.

The previous ellipsis and role models are the starting point. Every location
in the new grammar is generated as a separate span, including clauses where
textual order differs. Rows with a factual question elicit a real state read,
not a lookup of the premise as if it had already been established.
"""

import json
from hashlib import sha256
from random import Random

import torch
from torch.nn import functional as F

from .claims_train import batch
from .concept_train import ROOT
from .continual import digest
from .place_attribution import group as previous
from .place_view import BOUND_SCHEMA, Lens
from .place_view_ellipsis import sample as replay
from .place_view_lessons import Phrase
from .statement_source_course import item, pick, site
from .statement_source_spans import entity

PARENT = "n1_place_view_attribution"
NAME = "n1_place_view_grounded"
STEPS = 3200
SEED = 862754
DEPENDENCIES = (
    "place_view",
    "place_attribution",
    "place_bound_fit",
    "place_view_lessons",
    "place_view_ellipsis",
    "place_view_transfer",
    "claims_train",
    "statement_source_spans",
    "statement_source_course",
)


def mark(kind, form, obj, where):
    out = []
    slots = [0] * 6
    for c in form:
        if c in "XY":
            col = 0 if c == "X" else 4
            if slots[col]:
                raise ValueError("duplicate pointer")
            val = obj if c == "X" else where
            slots[col : col + 2] = len(out) + 1, len(out) + len(val)
            out.extend(val)
        else:
            out.append(c)
    if kind in ("assert", "skip"):
        slots = [0] * 6
    if kind == "truth":
        slots[4:] = [0, 0]
    return Phrase("".join(out), kind, tuple(slots))


def draw(r):
    def p(s):
        return pick(r, s)

    obj = entity(r, item, (1, 2, 2, 2, 3, 3, 4, 5))
    loc = entity(r, site, (1, 2, 2, 2, 3, 3, 4, 5))
    intro = p(
        "||||||||||等下，|等等，|所以|对了，|再问个问题，|那|就是说|我听到了，|顺带问问|我想知道，|说起来，|回到刚才，|刚刚|刚才|刚刚那个，|好的，|当时|我想问的是|你说|还记得|你能不能告诉我|请问|能不能指出"
    )
    end = p("|||||？|？|？|?||呢|呀|吗|吧|呀？|啊|啊？|来着|来着？|，还记得吗|，对不对|，有印象吗")
    clause = (
        "X"
        + p(
            "在|在|在|在|就在|还在|落在|搁在|搁到|留在|放到|放在|被放在|藏到|丢在|留在了|藏在|摆在|放在了|可能在|到了|就在|原来在|确实在|跑到了|移到了|挪到了|搬到了|最后在|原先在"
        )
        + "Y"
    )
    if r.random() < 0.19:
        clause = p("Y里有X|Y那边放着X|Y有X|Y放了X|Y那里有X|Y能找到X|在Y看见了X|在Y见到了X|在Y找到了X")
    if r.random() < 0.19:
        clause = r.choice(("“" + clause + "”", "「" + clause + "」", "‘" + clause + "’"))
    prefix = p(
        "谁说|谁提到|谁跟你说|最初谁说|是谁说|谁当时说过|哪个人说|谁先讲的，|谁提过|你听谁讲|你听哪个人说|是谁提到过|是听哪一个人说|你是听谁说|最先是谁说|谁最早说的，|最早是谁说过|据谁说|哪个人给的消息，|谁讲到|这是谁说的，|谁以前说过"
    )
    suffix = p(
        "是谁说的|是谁说过的|是听谁说的|这话谁说的|这是谁讲的|这话是谁讲的|是哪位提的|的话是谁讲的|最初谁说的|的消息从哪儿来的|这话从哪里听的|，是谁告诉你的|，是哪几个人说的|，听谁讲的|的说法出自谁|，消息出自谁|的消息最早是从谁那里来的|，有人这么说吗|，这话是谁先说的|是谁给出的消息|，最先说这话的人叫什么|，说这话的都有谁|，谁说过这件事|这句的消息源是哪位"
    )
    new = r.choice((prefix + clause, clause + suffix))
    focus = p(
        "X的消息|关于X的事|X的下落|有关X的说法|X的说法|这条消息|这个说法|你提到的这件事|该消息|这事|这句话"
    )
    compare = r.choice(
        (
            (
                "outer",
                p(
                    "直接告诉你|谁最后转述|谁最后传给你|是谁最后告诉你|谁直接跟你说|谁最后提到|是谁转告你说"
                )
                + clause
                + p("的|这件事|的是哪一位|这话呢"),
            ),
            (
                "outer",
                clause
                + p(
                    "，谁最后转述的|，谁直接告诉我的|是谁最后转告的|这句话最外层是谁说的|这话传到你耳朵里时是谁说的"
                ),
            ),
            (
                "nearest",
                focus
                + p(
                    "是从谁那里来的|是谁说的|的消息源是谁|最早是哪里听到的|的最初来源是谁|都有哪些人说过"
                ),
            ),
            (
                "nearest",
                p(
                    "谁说的|谁告诉你的|这是谁先提到的|谁最先说的|哪个人传的|消息来源是谁|谁先开口的|是谁传出来的话|原先谁这样说|是听谁说的"
                ),
            ),
            (
                "agent",
                p("谁核实过|谁确定过|谁确认|谁亲眼见过|谁亲自证实|谁核对了|谁实际见到|谁亲手验证了")
                + clause,
            ),
            (
                "agent",
                clause
                + p(
                    "是哪个人验证过的|有人亲自核对过吗|，谁核实过|，去查看的是谁|这是谁确认的|，你知道谁核实的吗"
                ),
            ),
            (
                "truth",
                clause
                + p(
                    "这消息是真的吗|是真的吗|被确认过吗|的消息可信不|是真的还是假的|能当真吗|有没有证据"
                ),
            ),
            (
                "truth",
                "X"
                + p("真在|确实在|真的还在|是不是在|真的在|还在|其实在|是在|就放在")
                + "Y"
                + p("吗||嘛|吧|是真的吗"),
            ),
            (
                "skip",
                p(
                    "谁把X带去了Y|谁把X放到了Y|Y里谁在拿X|谁送X到Y的|谁把X挪到了Y|谁去Y取了X|谁跟你说我想休息|我说X在Y了吗|把X放到Y里怎么做|帮我把X送到Y|如果要去Y拿X，应该怎么走|你说你想去Y找X"
                ),
            ),
            (
                "assert",
                p(
                    "小雷说|郝老师说|范阿姨讲|听老庄说|齐哥说过|她说|我后来核实了，|听说|李飞跟我说过|他们都说|刚接到消息，"
                )
                + clause,
            ),
        )
    )
    return (
        mark("nearest", intro + new + end, obj, loc),
        mark(compare[0], intro + compare[1] + end, obj, loc),
    )


def examples(r):
    block = [x for _ in range(7) for x in draw(r)]
    old = [x for _ in range(5) for x in previous(r) if x.intent != "nearest" or not x.slots[0]]
    block.extend(old[:6])
    block.extend(replay(r) for _ in range(32 - len(block)))
    r.shuffle(block)
    if any(len(x.text) > 94 for x in block):
        raise ValueError("long row")
    return block


def fingerprint(rows, h):
    for row in rows:
        h.update((json.dumps((row.text, row.intent, row.slots), ensure_ascii=False) + "\n").encode())


def train():
    torch.set_num_threads(1)
    torch.manual_seed(SEED)
    rng = Random(SEED)
    parent = ROOT / "adapters" / (PARENT + ".pt")
    path = ROOT / "adapters" / (NAME + ".pt")
    target = ROOT / "results" / ("train_" + NAME + ".json")
    if path.exists() or target.exists():
        raise FileExistsError(NAME)
    model = Lens.load(PARENT).train()
    model.emb.requires_grad_(False)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=0.00054, weight_decay=0.006)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, STEPS, eta_min=0.00006)
    report = dict(
        seed=SEED,
        steps=STEPS,
        trainable=sum(p.numel() for p in params),
        parent=digest(parent),
        sources={f + ".py": digest(ROOT / (f + ".py")) for f in DEPENDENCIES},
        items=32 * STEPS,
        history=[],
        scope="Synthetic utterance role and offset training. No target claims, answers or web logs loaded.",
    )
    h = sha256()
    good = 0
    for i in range(1, STEPS + 1):
        rows = examples(rng)
        fingerprint(rows, h)
        x, y = batch(rows)
        pred = model(*x)
        loss = sum(
            F.cross_entropy(o, goal, label_smoothing=0.005)
            for o, goal in zip(pred[:3], y[:3], strict=True)
        )
        xy = F.cross_entropy(pred[-1].flatten(0, 1), y[-1].flatten(), reduction="none").view(-1, 6)
        loss += 2 * (xy * torch.where(y[-1] > 0, 3.0, 0.36)).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
        opt.step()
        sched.step()
        with torch.no_grad():
            good += int(
                torch.stack(
                    [
                        (o.argmax(-1) == goal).reshape(len(rows), -1).all(-1)
                        for o, goal in zip(pred, y, strict=True)
                    ]
                )
                .all(0)
                .sum()
            )
        if i % 200 == 0:
            report["history"].append(dict(step=i, correct=good, total=6400))
            print(report["history"][-1], flush=True)
            good = 0
    if any(digest(ROOT / f) != val for f, val in report["sources"].items()):
        raise RuntimeError("sources changed")
    with path.open("xb") as out:
        torch.save(dict(schema=BOUND_SCHEMA, model=model.state_dict()), out)
    report.update(sha256=digest(path), training_sha256=h.hexdigest())
    with target.open("x", encoding="utf8") as out:
        json.dump(report, out, indent=2)
        out.write("\n")


if __name__ == "__main__":
    train()

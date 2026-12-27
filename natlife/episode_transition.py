"""Fit the existing event pointers to a transition, correction or indirect question.

A training record has one subject and exactly one current relation (or none).
Both clauses in a transition refer to the same item. No additional dialogue
router is needed. An earlier handoff alone is not proof of a later packing.
"""

import argparse
from hashlib import sha256
import json
from random import Random
from time import monotonic

import torch
from torch.nn import functional as F

from .continual import digest
from .episode_graph import EpisodeGraph
from .episode_graph_course import BINS, MODIFIERS, PEOPLE, SITES, THINGS, Example, extra_sample
from .episode_graph_reader import MODEL, OPS, REFS, ROOT, SCHEMA, Reader

NAME = "episode_transition"
OPEN = (
    "A把X交给B|A先把X转交给了B|B从A手里接过X|A把X给了B|B接过A的X|B收下A递来的X|"
    "A将X托付给B|A请B收好X|A拿出X递给B|A先给B一件X|A把X还给B|A把X递到B手里|A把X转给B保管"
)
PUT = (
    "A把X装进了Y|A把X塞进Y中|A把X收进Y|A随手把X塞进Y|A接着把X搁进Y|A把X装进Y|"
    "A将X放进了Y|A将X装入Y|A把X放在Y里|A把X藏进了Y|A把X放入Y中|A把X装到Y里面|"
    "A转身就将X收进Y|A最后把X装到了Y里|A又把X藏进Y|A当场把X放入Y|A把X收到Y里|"
    "A随后将X塞进Y里|A把X放进Y|A把X塞到了Y里|A将X搁到了Y里|A把X放进了Y里|A又将X放进Y"
)
CHANGE = (
    "我把顺序说反了，|纠正一下，|刚刚记岔了，|不对不对，|我记错了，|补充一下，|"
    "有件事要改一下，|我才发现说错了，|我前面搞错了，|说错了啊，|我记混了，|"
    "哎，前面我讲错了，|等等，|不对，前面说得不对，|不是刚才说的地方，|我刚说错了，|"
    "我弄反了，|我又去看了，|改一下，|我得改口了，|上次那句不算，|是这样，||"
)
DEICTIC = "那只|这只|那个|这个|那一个|那件|这件|那一只|前面那只|上面那个|先前那个|刚才那只|刚刚那个|那个|这一个|那只|之前那只|那一个|上次那个|那个|"
WHERE = (
    "X我该朝哪边找|要找X得去哪边|X应该在哪儿找|X现在得上哪儿去找|去什么地方能找到X|"
    "找X的话要去哪|X往哪儿找|X应该去哪找|我得去哪找X|X要上哪找|上哪里找X合适|"
    "X该往哪里找|想拿X得跑哪去|去哪里能拿到X|我想去拿X，该去哪|现在该往哪找X|"
    "去拿X得去哪里|要寻X的话得去哪|该去什么地方拿X|找X的话，我该往哪儿去|"
    "我去哪里能找到X|要是去取X，得往哪儿走|X还能在什么地方找到|X怎么找回来|"
    "该上哪去取X|上哪能找着X|去哪儿拿X|X该去哪找|我得上哪取X|X如今应该到哪找"
)
REQUEST = "||说一下，|麻烦你，|能不能帮我回忆一下，|替我寻思一下，|来帮个忙，|你帮忙想想，|请告诉我，|你帮我回忆一下，|请问，|那|所以说，|照你记的，|你给我想想，|我打算出发了，"
LOCATE = "X在Y|X就搁在Y|X就在Y|X现在在Y|X其实在Y|X让A挪去Y了|X放在Y|X被搬去了Y|X丢在Y|X实际上放在Y|X放到了Y|X就放在Y|X已经搬到Y了|X原来在Y那边|X留在Y|X搁在Y|X落在Y|X摆在Y|X移到了Y|X在Y"
NEGATE = (
    "小朋友转述说{}|有人跟我讲过{}|要是{}会怎样|我不清楚是不是{}|这句是台词：{}|"
    "听他们说，{}|还记得我假设过{}吗|如果{}呢|你可别以为{}|他猜测{}|"
    "试着翻一下「{}」|我没说过{}|没证据证明{}|只是举个例子，{}|并没有人说{}|"
    "他希望{}|我猜{}|假装{}|要知道是不是真的{}|故事里，{}|他们以为{}|"
    "我只是在排练：{}|{}，这话谁说的|{}，这句话照读一下|{}，这只是个想象|"
    "我梦见{}|没准{}|{}，有没有这种可能|会不会是{}|{}，你信不信|他们说的原话是：{}"
)
SCOPE = (
    "A打算把X收进Y|A忘了把X放进Y|A压根没把X装进Y|A没有把X交给B|A想让B把X放进Y|"
    "A没舍得把X给B|A说要把X放进Y|A想把X收在Y里|A当时差点把X塞进Y|"
    "你把X放进Y行吗|请提醒A把X交给B|A真把X放进Y了吗|A没把X塞进Y|A不肯把X放到Y里|"
    "X一般放哪里合适|你觉得X应该放到哪|去哪儿买X比较好|什么地方能买到X|"
    "上哪能碰见A|听说X在Y的有谁|说X在Y的那人是谁|你凭什么说X在Y|刚才是A提到X在Y吗|"
    "我不记得X在哪了|A觉得X在哪|这个X值多少钱|不是真的把X交出去了|我不想去找X|能不能不要问我X在哪里"
)
JOIN = ("，", "，", ",", "。", "，后来", "，然后", "，结果", "。之后", "，之后", "；", "，紧接着", "，随即", "，过了一小会儿")
END = ("", "", "。", "。", "！", "了", "啦", "啊。")
QUERY_END = ("", "？", "?", "啊", "呀？", "呢", "才对", "来着", "比较好？", "呢？")
BAGS = "衣袋 零件袋 文具盒 手提包 手袋 梳妆匣 丝绸盒 木柜 纸包 手提箱 口袋 小包 旅行包 钱包 包 装备袋 工具包 皮袋 篓子 框子 篮筐 盒 箱 袋子 背篓 纸箱 提袋 笔盒 杯子 鞋袋 抽屉 布兜 衣兜 档案夹 信封 书箱".split()


def vocabulary(parent):
    patterns = (OPEN, PUT, CHANGE, DEICTIC, WHERE, REQUEST, LOCATE, NEGATE, SCOPE, *JOIN, *END, *QUERY_END)
    return parent + "".join(sorted(set("".join(patterns)) - set(parent + "|XYAB{}")))


def instantiate(form, op, x, y="", a="", b=""):
    values = dict(X=x, Y=y, A=a, B=b)
    spans = {k: (0, 0) for k in values}
    s = ""
    for ch in form:
        if ch in values:
            value = values[ch]
            if not value:
                raise ValueError(form)
            if op != "skip":
                spans[ch] = (len(s)+1, len(s)+len(value))
            s += value
        else:
            s += ch
    return Example(s, op, tuple(v for k in "XYA" for v in spans[k]), ("name",) * 3)


def sample(r):
    def p(options):
        return r.choice(options.split("|"))

    def name(words):
        if r.random() < 0.18:
            return "".join(chr(r.randrange(0x6400, 0x9FA0)) for _ in range(r.randint(1, 4)))
        return r.choice(words)

    x = name(THINGS)
    if r.random() < 0.22:
        x = r.choice(MODIFIERS) + x
    y = name(BAGS + BINS)
    if r.random() < 0.56:
        y = r.choice(MODIFIERS) + y
    a, b = name(PEOPLE), name(PEOPLE)
    while a == b:
        b = name(PEOPLE)
    first = instantiate(p(OPEN), "skip", x, y, a, b).text
    join = r.choice(JOIN)
    roll = r.random()
    if roll < 0.27:
        # The agent in the second event is the recipient in the first one.
        # The last explicit relation supersedes custody for the current location.
        second = p(PUT)
        if r.random() < 0.36:
            second = second.replace("X", "它")
            # The still-lexical first mention remains the only item span.
            lead = p(OPEN).replace("A", a).replace("B", b) + join
        else:
            lead = first + join
        return instantiate(lead + second + r.choice(END), "inside", x, y, b)
    if roll < 0.44:
        subject = r.choice(BAGS) if r.random() < 0.8 else x
        return instantiate(p(CHANGE) + p(DEICTIC) + p(LOCATE) + r.choice(END), "place",
                           subject, name(SITES), a)
    if roll < 0.61:
        return instantiate(p(REQUEST) + p(WHERE) + r.choice(QUERY_END), "where", x)
    if roll < 0.70:
        return instantiate(p(CHANGE) + p(PUT) + r.choice(END), "inside", x, y, b)
    if roll < 0.80:
        row = p(SCOPE)
    elif roll < 0.91:
        row = p(NEGATE).format(first + join + p(PUT))
    else:
        row = p(NEGATE).format(r.choice((p(LOCATE), p(PUT), p(WHERE), p(OPEN))))
    return instantiate(row + r.choice(END), "skip", x, y, b, a)


def batches(seed, size):
    rng = Random(seed)
    while True:
        yield [sample(rng) if rng.random() < 0.58 else extra_sample(rng) for _ in range(size)]


def step(model, rows):
    ids = model.encode([ex.text for ex in rows])
    spans = torch.tensor([ex.spans for ex in rows])
    starts = spans[:, ::2]
    ops = torch.tensor([OPS.index(ex.op) for ex in rows])
    ref = torch.tensor([[REFS.index(k) for k in ex.refs] for ex in rows])
    event, ptr, roles = model(ids, starts)
    active = starts.ne(0)
    loss = F.cross_entropy(event, ops) + 2.8 * F.cross_entropy(ptr.flatten(0, 1), spans.flatten())
    if active.any():
        loss = loss + 0.4 * F.cross_entropy(roles[active], ref[active])
    return loss


def train(tag, steps, seed, batch):
    if not tag.isalnum() or steps < 10 or batch < 1:
        raise ValueError("bad configuration")
    name = NAME + "_" + tag
    path = ROOT / "adapters" / (name + ".pt")
    report = ROOT / "results" / ("train_" + name + ".json")
    if path.exists() or report.exists():
        raise FileExistsError(name)
    verified = json.loads((ROOT / "results" / "episode_graph_eval.json").read_text("utf8"))
    parent = digest(MODEL)
    if parent != verified["checkpoint_sha256"]:
        raise ValueError("different parent")
    files = {n + ".py": digest(ROOT / (n + ".py")) for n in (
        "episode_transition", "episode_graph_course", "episode_graph_reader", "quantity_net",
        "episode_graph", "episode_graph_alias",
    )}
    torch.manual_seed(seed)
    old = EpisodeGraph.load()
    model = Reader(vocabulary(old.reader.vocab))
    state = old.reader.state_dict()
    weight = model.embed.weight.detach().clone()
    weight[:len(state["embed.weight"])].copy_(state["embed.weight"])
    state["embed.weight"] = weight
    model.load_state_dict(state)
    opt = torch.optim.AdamW(model.parameters(), lr=0.00083)
    schedule = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=0.00083, total_steps=steps, pct_start=0.08)
    start = monotonic()
    seq, h, history = batches(seed, batch), sha256(), []
    for i in range(1, steps + 1):
        rows = next(seq)
        for row in rows:
            h.update((repr(row) + "\n").encode())
        loss = step(model, rows)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2, error_if_nonfinite=True)
        opt.step()
        schedule.step()
        if i == 1 or i == steps or i % 200 == 0:
            history.append(dict(step=i, elapsed=round(monotonic()-start, 2), loss=round(loss.item(), 6)))
            print(name, history[-1], flush=True)
    if parent != digest(MODEL) or any(digest(ROOT / n) != v for n, v in files.items()):
        raise ValueError("changed source")
    with path.open("xb") as f:
        torch.save(dict(schema=SCHEMA, vocab=model.vocab, model=model.state_dict(),
                        endings=old.names.endings, alias=old.names.state_dict()), f)
    result = dict(checkpoint=path.name, sha256=digest(path), parent=MODEL.name, parent_sha256=parent,
                  batch=batch, seed=seed, steps=steps, row_sha256=h.hexdigest(), history=history,
                  sources=files, parameters=sum(p.numel() for p in model.parameters()),
                  scope="One utterance. Pointers target a single updated relation, not a full event log.")
    with report.open("x", encoding="utf8") as f:
        json.dump(result, f, indent=2)
        f.write("\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("tag")
    parser.add_argument("--seed", type=int, default=616024)
    parser.add_argument("--steps", type=int, default=2800)
    parser.add_argument("--batch", type=int, default=48)
    torch.set_num_threads(1)
    train(**vars(parser.parse_args()))

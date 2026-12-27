"""Joint relation, operand and speech-act replay with matched material negatives."""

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
from .episode_transition import (
    BAGS, CHANGE, DEICTIC, END, JOIN, LOCATE, NAME, NEGATE, OPEN, PUT, QUERY_END, REQUEST, WHERE,
    instantiate, sample,
)
from .episode_transition_load import load

MATERIAL = (
    "给我读一下，{}|照着这个念：{}|替我复述一下{}|请照念，{}|朗读{}|照着说，{}|"
    "把「{}」译成西班牙语|把‘{}’翻成法语|把“{}”翻译成韩语|把下面内容转成英文，{}|"
    "原样复述{}|复读机，{}|这段话你照着读，{}|不要把{}当成事实|他提过{}，没验证过|"
    "别人说{}，我并没有确认|我排练的是「{}」|{}，照着念一遍|{}，你原封不动地复述一遍|"
    "「{}」怎么用英文说|‘{}’这句有语病吗|这只是台词，{}|我想问的是{}这句话怎么翻译|"
    "跟我念：{}|我只是打个比方，{}|我没叫你记下{}|有人瞎猜{}|我不相信{}|假若{}怎么办|"
    "你说要是{}那就糟了|我随便打个比方，{}|我没告诉过你{}|谁跟你说{}的|{}，这只是演习|"
    "这话是听来的，{}|我可没说{}|你在猜{}吗|如果说{}呢|听小梁说过{}|传闻{}|跟读：{}"
)
MORE_OPEN = (
    "A当时给B一件X|A拿X给B|B从A手中接了X|A把X交到B手上|A给了B一样东西叫X|"
    "A把X递过去给B|是A递给B的X|A把X转给了B|B接住A交来的X|A把X交由B保管|"
    "A先是把X交给B|A将X交到B手中|A把X托付给了B|A先把X递给B|B从A手里拿到X"
)
MORE_PUT = (
    "A回身就把X收在Y里面|A就把X丢进了Y|A转手将X搁进Y|A随后把X塞进了Y|A将X放到了Y里面|"
    "A站起身把X装到Y里|A接着将X藏入Y中|A又随手把X往Y里一放|A马上把X装入了Y|A就将X放入了Y|"
    "A把X收到了Y里面|A把X搁到Y中|A转过身把X收进了Y|A随即把X装进了Y里|A又给X塞进Y|"
    "A把X藏到了Y里|A又把X放到了Y里|A把X塞在Y里了|A把X放进Y后就走了"
)
SYN = ("接下来", "没多久", "后面", "过会儿", "随后", "后来", "紧跟着", "之后", "这时", "不久后", "", "", "")
QUESTION = (
    "我想拿回X，得往哪里走|X上哪找得到|X该从哪个地方找|找X得去什么地方|"
    "X现在跑哪儿去找|我在哪里能找到X|X现在要去什么地方取|我想找回X，应该到哪去|"
    "X要朝哪里找|想拿到X，我得去哪儿|我能从哪儿找回X|请问在什么地方找得到X|"
    "我要是去找X，该去哪儿一趟|为了取回X我该往哪去|如果去取X，往哪走|"
    "现在还能去哪儿找X|X能在哪儿找着|可以告诉我去哪拿X吗|你记得X放去哪了吗|"
    "X究竟得到哪里找|去哪里才能找着X|X落在什么地方了|X现在在什么地方来着|"
    "我应该到哪儿找X|X在哪里取|想找到X得去哪个地方|要找X该去哪里一趟"
)
DIRECT = "X现在就在Y|X放在Y|X在Y|X就在Y|X留在Y了|X摆到了Y|X被搬到Y了|X转移到Y了|X现在搁在Y|X就搁在Y|X刚挪到了Y|X其实放在Y"
SMALL = "佩饰 徽章 绢花 铜章 照片 磁卡 章子 钢尺 书本 配件 硬币 动力环 银镯 发圈 铁丝 电极 笛子 路条 盆花 卷宗 量杯 雕刻刀 模型 图章 洋娃娃".split()
FOILS = (
    "A没有把X交给B，B也没把X藏进Y|A本来要把X交给B，但是没交成|"
    "A把X给B了吗，B是不是把X放进了Y|先别把X交给B，他不该把X装进Y|"
    "A差点就把X塞到Y里了|A根本没把X交给B|那个X还没交到B手里|"
    "不是A交给B的X，B也没有把X装进Y|别说X在Y|谁说X现在还放在Y的|"
    "哪儿有卖X的|哪个商场能买到X|X在哪一年出现的|你觉得应该到哪儿买X|"
    "我想学着做X去哪学|我应该在哪里买X|哪儿有收X的|我应该把X装进Y吗"
)


def vocabulary(prior):
    more = MATERIAL + MORE_OPEN + MORE_PUT + QUESTION + DIRECT + FOILS + "".join(SYN) + "，。?!？！"
    return prior + "".join(sorted(set(more) - set(prior + "XYAB|{}")))


def paired(r):
    def p(choices):
        return r.choice(choices.split("|"))

    def entity(words):
        if r.random() < 0.31:
            return "".join(chr(r.randrange(0x4e20, 0x9640)) for _ in range(r.randint(1, 5)))
        return r.choice(words)

    x, bag, location = entity(THINGS + SMALL), entity(BAGS + BINS), entity(SITES)
    if r.random() < 0.72:
        bag = r.choice(MODIFIERS) + bag
    a, b = entity(PEOPLE), entity(PEOPLE)
    while a == b:
        b = entity(PEOPLE)
    t = r.random()
    if t < 0.38:
        head = p(OPEN + "|" + MORE_OPEN).replace("A", a).replace("B", b)
        tail = p(PUT + "|" + MORE_PUT)
        if r.random() < 0.51:
            tail = tail.replace("X", r.choice(("它", "它", "这东西", "那东西", "这件东西")))
        else:
            head = head.replace("X", x)
        link = r.choice(JOIN) if r.random() < 0.38 else r.choice(("，", "。", "；", ",")) + r.choice(SYN)
        primary = instantiate(head + link + tail, "inside", x, bag, b)
    elif t < 0.63:
        prefix = p(CHANGE) + p(DEICTIC) if r.random() < 0.56 else ""
        primary = instantiate(prefix + p(DIRECT + "|" + LOCATE), "place", bag, location, a)
    elif t < 0.78:
        primary = instantiate(p(PUT), "inside", x, bag, a)
    else:
        phrase = p(QUESTION + "|" + WHERE)
        primary = instantiate((p(REQUEST) if r.random() < 0.5 else "") + phrase, "where", x)
    content = primary.text
    suffix = r.choice(QUERY_END if primary.op == "where" else END)
    if r.random() < 0.12:
        other = instantiate(p(FOILS), "skip", x, bag, a, b).text
    else:
        other = p(MATERIAL if r.random() < 0.8 else NEGATE).format(content)
    return (
        Example(content + suffix, primary.op, primary.spans, primary.refs),
        Example(other + r.choice(("", "。", "？")), "skip", (0,) * 6, ("name",) * 3),
    )


def batches(seed, size):
    if size % 8:
        raise ValueError("multiple of eight")
    r = Random(seed)
    while True:
        yield (
            [extra_sample(r) for _ in range(size * 3 // 8)]
            + [sample(r) for _ in range(size // 8)]
            + [item for _ in range(size // 4) for item in paired(r)]
        )


def loss(model, teacher, batch):
    n = len(batch) * 3 // 8
    texts = [row.text for row in batch]
    ids = model.encode(texts)
    spans = torch.tensor([ex.spans for ex in batch])
    starts = spans[:, ::2]
    labels = torch.tensor([OPS.index(ex.op) for ex in batch])
    refs = torch.tensor([[REFS.index(k) for k in ex.refs] for ex in batch])
    event, ptr, roles = model(ids, starts)
    active = starts.ne(0)
    event_loss = F.cross_entropy(event, labels)
    pointer_loss = F.cross_entropy(ptr.flatten(0, 1), spans.flatten())
    role_loss = F.cross_entropy(roles[active], refs[active]) if active.any() else 0
    # Preserve uncertainty on older constructions. Pad on the teacher's own
    # character vocabulary, never supply answers to the model at evaluation.
    with torch.no_grad():
        old = teacher.encode(texts[:n])
        prior, position, _ = teacher(old, starts[:n])
    def kl(student, target):
        return 4 * F.kl_div((student / 2).log_softmax(-1), (target / 2).softmax(-1),
                            reduction="batchmean")
    replay = kl(event[:n], prior) + kl(ptr[:n, :, :old.shape[1]+1].flatten(0, 1), position.flatten(0, 1))
    values = event[len(batch)//2:].reshape(-1, 2, len(OPS))
    labels_live = labels[len(batch)//2::2]
    real = values[:, 0].gather(1, labels_live[:, None]).flatten()
    denied = values[:, 1].gather(1, labels_live[:, None]).flatten()
    contrast = F.relu(4.0 - (real - values[:, 0, 0]) + (denied - values[:, 1, 0])).mean()
    return event_loss + 2.8 * pointer_loss + 0.4 * role_loss + 0.13 * replay + 0.07 * contrast


def train(tag, seed, steps, batch):
    if not tag.isalnum() or steps < 100:
        raise ValueError("configuration")
    name = NAME + "_" + tag
    path = ROOT / "adapters" / (name + ".pt")
    report = ROOT / "results" / ("train_" + name + ".json")
    if path.exists() or report.exists():
        raise FileExistsError(name)
    meta = json.loads((ROOT / "results" / "train_episode_transition_a.json").read_text("utf8"))
    files = {**meta["sources"], **{f: digest(ROOT / f) for f in (
        "episode_transfer_fit.py", "episode_transition_load.py",
    )}}
    def check():
        if digest(MODEL) != meta["parent_sha256"] or digest(ROOT / "adapters" / meta["checkpoint"]) != meta["sha256"]:
            raise ValueError("changed parent")
        if any(digest(ROOT / n) != v for n, v in files.items()):
            raise ValueError("changed inputs")
    check()
    torch.manual_seed(seed)
    old = load("episode_transition_a")
    teacher = EpisodeGraph.load().reader.requires_grad_(False)
    net = Reader(vocabulary(old.reader.vocab))
    state = old.reader.state_dict()
    table = net.embed.weight.detach().clone()
    table[:len(state["embed.weight"])].copy_(state["embed.weight"])
    state["embed.weight"] = table
    net.load_state_dict(state)
    seq, h = batches(seed, batch), sha256()
    opt = torch.optim.AdamW(net.parameters(), lr=0.00065)
    schedule = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=0.00065, total_steps=steps, pct_start=0.06)
    start, history = monotonic(), []
    for i in range(1, steps + 1):
        rows = next(seq)
        for row in rows:
            h.update((repr(row) + "\n").encode())
        value = loss(net, teacher, rows)
        opt.zero_grad(set_to_none=True)
        value.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 2, error_if_nonfinite=True)
        opt.step()
        schedule.step()
        if i in (1, steps) or i % 200 == 0:
            history.append(dict(step=i, elapsed=round(monotonic()-start, 2), loss=round(value.item(), 6)))
            print(name, history[-1], flush=True)
    check()
    with path.open("xb") as f:
        torch.save(dict(schema=SCHEMA, vocab=net.vocab, model=net.state_dict(),
                        endings=old.names.endings, alias=old.names.state_dict()), f)
    result = dict(checkpoint=path.name, sha256=digest(path), parent=meta["checkpoint"],
                  parent_sha256=meta["sha256"], replay_sha256=meta["parent_sha256"], batch=batch,
                  seed=seed, steps=steps, row_sha256=h.hexdigest(), history=history, sources=files,
                  parameters=sum(p.numel() for p in net.parameters()),
                  scope="One relation per input, expanded paired scope supervision and frozen parent imitation.")
    with report.open("x", encoding="utf8") as f:
        json.dump(result, f, indent=2)
        f.write("\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("tag")
    parser.add_argument("--seed", type=int, default=126772)
    parser.add_argument("--steps", type=int, default=2700)
    parser.add_argument("--batch", type=int, default=48)
    torch.set_num_threads(1)
    train(**vars(parser.parse_args()))

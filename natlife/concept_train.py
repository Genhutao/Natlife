"""Train the sparse N1 trunk and its recurrent concept readout from tokenized Chinese turns."""

import argparse
import json
import random
import time
from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path

import torch
from torch.nn import functional as F

from .concept_model import ConceptNatlife
from .continual import digest
from .model import NatlifeConfig, load_bytebpe_tokenizer
from .turn_curriculum import natural_sample

ROOT = Path(__file__).resolve().parent
VOCAB = "山水火风雨雪月石桥松花橘春夏秋冬草林川日云蓝青天海龙河星黄燕茶柳虎梅香南北西东竹白红橙紫绿书树金鱼牛马羊兔船车鸟米灯钟桌叶门衣江冰果田猫狗刀笔鸡笛桃杏瓜枣杉帆泉森墨明光沙湖露岸霞池贝珠帕帘梦羽棋鹤琴岚岸笋浪苗岛粥糖盐琴莲"
MOODS = {"开心": "赞", "难过": "陪", "生气": "听", "紧张": "等"}
CONFIG = NatlifeConfig(
    d_model=64,
    n_layers=2,
    n_heads=4,
    n_kv_heads=2,
    initial_experts=4,
    top_k=2,
    max_seq_len=48,
    local_window_size=32,
    expert_hidden=80,
    shared_hidden=48,
)


@lru_cache(maxsize=1)
def tokenizer():
    return load_bytebpe_tokenizer()


@lru_cache(maxsize=8192)
def tokens(text):
    return tokenizer().encode(text, allow_special=False)


@lru_cache(maxsize=2)
def names(test):
    all_names = [
        v
        for v in dict.fromkeys(VOCAB)
        if len(tokens(v)) == 1 and tokens(v)[0] in tokens("「" + v + "」")
    ]
    assert len(all_names) >= 72
    return all_names[-32:] if test else all_names[:-32]


@dataclass
class Sample:
    turns: list
    query: str | None
    target: str
    first: int
    second: int
    focus: int
    switches: tuple
    kind: str
    third: int = -100


def scenario(rng, test=False, kind=None, variant=False, extra=0):
    # Labels refer to the actual shuffled source turns. Only raw utterances go through the network.
    kind = kind or rng.choice(
        ["direct", "chain", "implicit", "implicit_chain", "affect", "affect", "expired", "update"]
    )
    a, b, c, d, e, f, g, h, i, j, k, l, *other = rng.sample(names(test), 12 + extra)

    def put(x, y):
        fmt = rng.choice(("「{}」放在「{}」。", "「{}」装在「{}」里。", "把「{}」收进「{}」。"))
        return fmt.format(x, y)

    def focus(x):
        return rng.choice(("再说说「{}」。", "接下来聊「{}」。", "我指的是「{}」。")).format(x)

    affect = kind == "affect"
    chain = kind in ("chain", "implicit_chain", "affect")
    implicit = kind in ("implicit", "implicit_chain", "expired") or (affect and rng.random() < 0.5)
    expired = kind == "expired"
    update = kind == "update"
    mood, contrast = rng.sample(list(MOODS), 2)
    if affect:
        facts = [
            ("a", f"「{a}」的搭档是「{b}」。"),
            ("b", f"「{b}」感觉「{mood}」。"),
            ("d", f"「{d}」的搭档是「{e}」。"),
            ("e", f"「{e}」感觉「{contrast}」。"),
        ]
    else:
        facts = [("a", put(a, b)), ("b", put(b, c)), ("d", put(d, e)), ("e", put(e, f))]
    facts += [("noise", put(g, h)), ("noise", put(i, j))]
    if update:
        facts[4] = ("old", put(a, k))
    facts.extend(("noise", put(v, rng.choice([g, k, l]))) for v in other)
    rng.shuffle(facts)
    if update:
        order = [name for name, _ in facts]
        old, new = order.index("old"), order.index("a")
        if old > new:
            facts[old], facts[new] = facts[new], facts[old]
    salient, earlier = (a, d) if implicit or rng.random() < 0.5 else (d, a)
    pos = 1 if expired else len(facts) - rng.randint(0, 2)
    facts.insert(pos, ("focus", focus(salient)))
    facts.insert(rng.randint(0, pos), ("previous", focus(earlier)))
    order = [name for name, _ in facts]
    who = "它" if implicit else f"「{a}」"
    if affect:
        who = "他" if implicit else f"「{a}」"
        query = who + "的搭档需要哪种回应？"
    elif chain:
        query = who + rng.choice(("在哪个房间？", "最后在哪一处？"))
    else:
        query = who + rng.choice(("直接放在哪里？", "放在哪个容器里？"))
    if variant:
        query = who + (
            "的搭档应该怎么回应？" if affect else "最终在哪个房间里？" if chain else "直接在哪个容器中？"
        )
    target = "问" if expired else MOODS[mood] if affect else c if chain else b
    return Sample(
        [text for _, text in facts],
        query,
        target,
        len(facts) if expired else order.index("a"),
        order.index("b") if chain else -100,
        len(facts) if expired else order.index("focus"),
        (implicit, chain, affect),
        kind,
    )


def pack(texts):
    # A single non-text start symbol lets the model read its state on an idle tick.
    rows = [[0] if text is None else tokens(text) for text in texts]
    lengths = torch.tensor([len(r) for r in rows])
    width = int(lengths.max())
    return torch.tensor([r + [0] * (width - len(r)) for r in rows]), lengths


def batch(samples):
    n = len(samples[0].turns)
    x, l = pack([u for s in samples for u in s.turns])
    q, ql = pack([s.query for s in samples])
    return x.reshape(len(samples), n, -1), l.view(len(samples), n), q, ql


def objective(result, samples, table=None):
    target = torch.tensor([tokens(s.target)[0] for s in samples])
    if table is not None:
        target = table[target]
    loss = F.cross_entropy(result["logits"], target)
    for field in ("first", "second", "focus"):
        label = torch.tensor([getattr(s, field) for s in samples])
        if (label >= 0).any():
            loss = loss + 0.45 * F.cross_entropy(result[field], label)
    if "support" in result:
        y = torch.tensor([(s.target != "问", s.third >= 0) for s in samples], dtype=torch.float32)
        loss = loss + F.binary_cross_entropy_with_logits(result["support"], y)
        linked = torch.tensor([s.third for s in samples])
        if (linked >= 0).any():
            loss = loss + 0.4 * F.cross_entropy(result["third"], linked)
    gates = torch.tensor([s.switches for s in samples], dtype=torch.float32)
    loss = loss + 0.5 * F.binary_cross_entropy_with_logits(result["decisions"], gates)
    return loss + 0.005 * result["aux"], (result["logits"].argmax(-1) == target).float().mean()


def varied(rng, extra):
    # Compound documents use the normal tokenizer. Only vary layouts that preserve a complete entity token.
    s = scenario(rng, extra=extra)

    def paraphrase(text):
        import re

        words = re.findall("「([^」]+)」", text)
        x = text
        if rng.random() < 0.6:
            for start, forms in (
                ("接下来聊", ("接着说", "现在谈谈", "接下来看看")),
                ("我指的是", ("刚才我说的是", "先关注", "我说的是")),
                ("放在", ("在", "放进", "放在了")),
                ("装在", ("放在", "藏在", "收在")),
                ("感觉", ("感到", "很", "有点")),
                ("的搭档是", ("和他搭档的是", "的伙伴是", "的同伴是")),
                ("的搭档需要哪种回应", ("的伙伴需要什么回应", "的同伴需要哪种回应", "的搭档该怎么回应")),
                ("在哪个房间", ("所在的房间是哪间", "最后在哪个房间", "位于哪个房间")),
                ("直接放在哪里", ("直接放在哪儿", "被放进哪个容器", "直接放在哪个容器")),
                ("放在哪个容器里", ("在哪个容器", "放在哪个容器中", "装在哪里")),
            ):
                if start in x:
                    x = x.replace(start, rng.choice(forms))
                    break
        left, right = rng.choice([("「", "」"), ("「", "」"), ("“", "”"), ("", ""), ("", "")])
        x = x.replace("「", left).replace("」", right)
        return x if all(tokens(w)[0] in tokens(x) for w in words) else text

    s.query = paraphrase(s.query)
    s.turns = [paraphrase(t) for t in s.turns]
    return s


def diverse(rng, extra):
    # Geometric location and the container are distinguished independently of suffix and punctuation.
    s = varied(rng, extra)
    implicit, chain, affect = s.switches
    if not affect and rng.random() < 0.72:
        ref = (
            "它"
            if implicit
            else next((v for v in names(False) if v in s.query and v in s.turns[s.first]), None)
        )
        if not ref:
            return s
        noun = (
            rng.choice(["房间", "房间", "房间", "屋子"])
            if chain
            else rng.choice(["容器", "容器", "箱子"])
        )
        tail = rng.choice(["", "中", "里面", "里", "当中", "内"])
        s.query = (
            ref
            + rng.choice(["放在哪个", "在哪个", "是在哪个", "位于哪个", "装在哪个"])
            + noun
            + tail
            + "？"
        )
    return s


@lru_cache(maxsize=1)
def unused():
    return sorted(
        set(range(17000, 26000))
        - {tokens(v)[0] for v in names(True) + list(MOODS) + list(MOODS.values())}
    )


def anonymize(x, q, rng):
    # Data augmentation only: permute identity tokens consistently within a scenario.
    # Reserve held-out entities and avoid tokens used by structural words.
    ids = torch.tensor([tokens(v)[0] for v in names(False)])
    table = torch.arange(CONFIG.vocab_size)
    table[ids] = torch.tensor(rng.sample(unused(), len(ids)))
    return table[x], table[q], table


def train(
    path, steps=800, seed=91, freeze=False, mixed=False, augment=False, natural=False, extend=False
):
    torch.set_num_threads(4)
    torch.manual_seed(seed)
    rng = random.Random(seed)
    model = ConceptNatlife(CONFIG, log_age=mixed, lexical=natural)
    if natural:
        model.share_subwords(tokenizer())
    parent = None
    if extend:
        if not natural or not freeze or not augment or not mixed:
            raise ValueError("extension requires full natural configuration")
        parent = ROOT / "adapters" / "n1_natural.pt"
        model.load_state_dict(torch.load(parent, map_location="cpu", weights_only=True)["model"])
    if freeze:
        model.tok_emb.requires_grad_(False)
    opt = torch.optim.AdamW(model.parameters(), lr=0.0006 if extend else 0.002)
    start = time.perf_counter()
    log = []
    for step in range(1, steps + 1):
        extra = rng.choice([0, 0, 4, 8, 16]) if mixed else 0
        plain = natural and rng.random() < 0.55
        n = rng.choice([7, 8, 10, 12]) if plain else 0
        samples = [
            natural_sample(rng, n, Sample, MOODS, tokens, extend)
            if plain
            else diverse(rng, extra)
            if augment
            else varied(rng, extra)
            if mixed
            else scenario(rng)
            for _ in range(24)
        ]
        x, l, q, ql = batch(samples)
        table = None
        if augment and not plain and rng.random() < 0.8:
            x, q, table = anonymize(x, q, rng)
        state = model.remember(x, l)
        result = model(q, ql, memory=state)
        loss, acc = objective(result, samples, table)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1, error_if_nonfinite=True)
        opt.step()
        if step == 1 or step % 50 == 0 or step == steps:
            stat = dict(
                step=step,
                loss=round(loss.item(), 4),
                accuracy=round(acc.item(), 3),
                elapsed=round(time.perf_counter() - start, 1),
            )
            log.append(stat)
            print(stat, flush=True)
        if step % 200 == 0 or step == steps:
            dest = path if step == steps else path.with_suffix(f".step{step}.pt")
            torch.save(
                dict(
                    config=asdict(CONFIG),
                    model=model.state_dict(),
                    steps=step,
                    seed=seed,
                    mixed=mixed,
                    freeze=freeze,
                    augment=augment,
                    natural=natural,
                ),
                dest,
            )
    report = dict(
        config=asdict(CONFIG),
        parent_sha256=digest(parent) if parent else None,
        natural=natural,
        augment=augment,
        mixed=mixed,
        freeze=freeze,
        seed=seed,
        steps=steps,
        rows=steps * 24,
        parameters=model.total_parameter_count(),
        sha256=digest(path),
        log=log,
    )
    (ROOT / "results" / f"train_{path.stem}.json").write_text(
        json.dumps(report, indent=2), encoding="utf8"
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=800)
    ap.add_argument("--name", default="n1_concept")
    ap.add_argument("--freeze", action="store_true")
    ap.add_argument("--mixed", action="store_true")
    ap.add_argument("--augment", action="store_true")
    ap.add_argument("--natural", action="store_true")
    ap.add_argument("--extend", action="store_true")
    args = ap.parse_args()
    train(
        ROOT / "adapters" / (args.name + ".pt"),
        steps=args.steps,
        seed=107 if args.extend else 91,
        freeze=args.freeze,
        mixed=args.mixed,
        augment=args.augment,
        natural=args.natural,
        extend=args.extend,
    )

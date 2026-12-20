"""Train the N1 episode encoder on experiences, plans, corrections and time queries."""

import json
import random
import time
from dataclasses import asdict, dataclass
from functools import lru_cache

import torch
from torch.nn import functional as F

from .concept_train import CONFIG, ROOT, pack, tokenizer, tokens
from .continual import digest
from .episode_encoder import EpisodeEncoder

FOOD = "面条 米饭 火锅 蛋糕 苹果 牛奶 面包 酸奶 咖啡 鸡蛋 汉堡 披萨 寿司 牛肉 西瓜 香蕉 鸡肉 水果 土豆 巧克力 牛排 沙拉 饼干 豆浆 烧烤 粥 红薯 玉米 南瓜 燕麦 拉面 冰淇淋 黄瓜 奶茶 梨 桃子 花生 橘子 豆腐 糖果 烤鸭 大米".split()
PEERS = "姐姐 哥哥 妹妹 弟弟 老师 医生 奶奶 爸爸 妈妈 老王 老板 导演 经理 司机 叔叔 阿姨 同事 爷爷 邻居 同学 小米 小刚 小李 小明 小王 小红 小张 朋友 小强".split()
SLOTS = [
    ("早餐", "早饭", "早上", "早晨"),
    ("中午", "午餐", "午饭", "晌午"),
    ("晚餐", "晚饭", "晚上", "傍晚"),
]
AGES = {
    0: ("今天", "今日"),
    1: ("昨天", "昨日"),
    2: ("前天", "两天前"),
    7: ("一周前", "上周的今天"),
    24: ("二十四天前", "24天前"),
}
STRONG = (
    "第一次拿奖，",
    "这天我永远不会忘记。",
    "那次大吵了一架。",
    "太难忘了，",
    "记忆特别深，",
    "那天有很激烈的争执。",
    "这是毕业那天。",
    "人生第一次，",
)
ORDINARY = ("今天，", "很平常的一天。", "没什么特别的。", "", "顺便说一下，", "和平时一样，", "记一下，")


@dataclass
class Record:
    text: str
    slot: int
    age: int
    cue: str
    item: str
    write: bool
    vivid: bool


def sentence(rng, slot, peer, food, vivid=False, noise=False, test=False):
    t = rng.choice(SLOTS[slot])
    person = rng.choice(["跟", "和", "陪"]) + peer + "一起" if peer else ""
    prefix = rng.choice(STRONG if vivid else ORDINARY)
    fmt = rng.choice(
        [
            "{}我{}吃了{}。",
            "我{}{}吃的是{}。",
            "{}{}吃了{}。",
            "{}我{}点了{}。",
            "{}{}我吃了{}。",
            "我在{}{}点了{}。",
            "我记得{}{}吃了{}。",
            "{}，我{}吃了{}。",
            "{}我{}吃的是{}。",
            "{}我{}吃的就是{}。",
        ]
    )
    if noise:
        fmt = rng.choice(
            [
                "{}我计划{}吃{}。",
                "{}我想{}吃{}。",
                "{}我没{}吃{}。",
                "{}打算{}点{}。",
                "{}要不要{}吃{}？",
                "{}我不想{}吃{}。",
                "{}我想过{}吃{}，但没吃。",
            ]
        )
    if test:
        fmt = "{}我准备{}吃{}。" if noise else "我在{}{}吃了{}。"
    return Record(prefix + fmt.format(t, person, food), slot, -100, peer, food, not noise, vivid)


def question(rng, slot, age, peer, test=False):
    t = rng.choice(SLOTS[slot])
    day = rng.choice((*AGES.get(age, ()), str(age) + "天前")) if age < 32 else ""
    who = rng.choice(["和", "跟"]) + peer + "一起" if peer else ""
    fmt = rng.choice(
        [
            "{}{}我{}吃了什么？",
            "我{}{}{}吃的啥？",
            "想想看，我{}{}{}吃了啥？",
            "能记得{}{}{}吃的什么吗？",
            "回忆一下我{}{}{}吃了啥？",
            "{}{}{}点了什么？",
            "你记得{}{}我{}吃了啥吗？",
            "还记得我{}{}{}吃的是什么吗？",
            "回想一下，{}{}我{}吃了什么？",
            "能想起来{}{}我{}点了啥吗？",
            "可以回忆我{}{}{}吃的是啥吗？",
        ]
    )
    if test:
        fmt = "能想起我{}{}{}吃了什么吗？"
    return Record(fmt.format(day, t, who), slot, age, peer, "", False, False)


def sample(rng):
    k = rng.randrange(3)
    peer = rng.choice(PEERS[:-7]) if rng.random() < 0.68 else ""
    if rng.random() < 0.45:
        day = rng.choice([0, 1, 2, 7, 24, rng.randrange(32), rng.randrange(32), 32 if peer else 1])
        return question(rng, k, day, peer)
    return sentence(rng, k, peer, rng.choice(FOOD[:-10]), rng.random() < 0.28, rng.random() < 0.19)


@lru_cache(maxsize=8192)
def span(text, item):
    if not item:
        return ()
    ids = tokens(text)
    for i in range(len(ids) - 1, 0, -1):
        for k in range(1, min(4, i) + 1):
            if tokenizer().decode(ids[i - k : i]) == item:
                return tuple(range(i - k, i))
    return ()


def train(steps=3200):
    torch.set_num_threads(4)
    rng = random.Random(886)
    torch.manual_seed(886)
    parent = ROOT / "adapters" / "n1_depth.pt"
    path = ROOT / "adapters" / "n1_episode.pt"
    model = EpisodeEncoder(CONFIG)
    missing, extra = model.load_state_dict(
        torch.load(parent, map_location="cpu", weights_only=True)["model"], strict=False
    )
    assert not extra and all(k.startswith(("when.", "quality.", "span.")) for k in missing)
    model.tok_emb.requires_grad_(False)
    opt = torch.optim.AdamW(model.parameters(), lr=0.0016)
    report = dict(seed=886, steps=steps, rows=steps * 64, parent_sha256=digest(parent), log=[])
    start = time.perf_counter()
    reserved = {tokens(w)[0] for w in (*FOOD, *PEERS)}
    candidates = sorted(set(range(14500, 32000)) - reserved)
    for step in range(1, steps + 1):
        records = [sample(rng) for _ in range(64)]
        ids, l = pack([s.text for s in records])
        # Random lexical identities force use of syntactic context in both key and value heads.
        replacements = torch.arange(CONFIG.vocab_size)
        if rng.random() < 0.84:
            source = sorted(tokens(w)[0] for w in FOOD[:-10] + PEERS[:-7])
            replacements[source] = torch.tensor(rng.sample(candidates, len(source)))
            ids = replacements[ids]
        e = model.event(ids, l)
        slots = torch.tensor([s.slot for s in records])
        ages = torch.tensor([s.age for s in records])
        flags = torch.tensor([[s.write, s.vivid, bool(s.cue)] for s in records], dtype=torch.float32)
        loss = (
            F.cross_entropy(e.slot, slots)
            + F.cross_entropy(e.age, ages)
            + 2 * F.binary_cross_entropy_with_logits(e.flags, flags)
        )
        labels = torch.zeros_like(ids, dtype=torch.float32)
        for i, s in enumerate(records):
            if s.write:
                positions = span(s.text, s.item)
                if not positions:
                    labels[i] = -1
                else:
                    labels[i, list(positions)] = 1
        available = (labels >= 0) & (ids != 0)
        loss = loss + 2 * F.binary_cross_entropy_with_logits(
            e.spans[available], labels[available], pos_weight=torch.tensor(4.0)
        )
        for key in ("cue",):
            words = [getattr(s, key) for s in records]
            vi = torch.tensor([tokens(w)[0] if w else -100 for w in words])
            vi = torch.where(vi < 0, vi, replacements[vi])
            available = (vi[:, None] == ids).any(-1)
            actual = model.tok_emb(vi[available])
            loss = loss + 3 * (1 - F.cosine_similarity(getattr(e, key)[available], actual)).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1, error_if_nonfinite=True)
        opt.step()
        if step == 1 or step % 200 == 0 or step == steps:
            row = dict(
                step=step, loss=round(loss.item(), 4), elapsed=round(time.perf_counter() - start, 2)
            )
            report["log"].append(row)
            print(row, flush=True)
    torch.save(dict(config=asdict(CONFIG), model=model.state_dict()), path)
    report["sha256"] = digest(path)
    (ROOT / "results" / "train_n1_episode.json").write_text(
        json.dumps(report, indent=2), encoding="utf8"
    )


if __name__ == "__main__":
    train()

"""Finetune the event writer using reviewed language variations and exclusions.

The local teacher produced surface variants only, never a memory, a logit,
a target at inference time, or a conversation with a user. We clean, review
and abstract the surfaces, then resample entities for each training batch.
"""

import json
from collections import Counter
from hashlib import sha256
from pathlib import Path
from random import Random

import torch
from torch.nn import functional as F

from .concept_train import ROOT
from .continual import digest
from .native_binding import FIELDS, ROLES, SLOTS, SPANS, Binder
from .native_binding_lessons import CLOCK, annotated, initial, synthetic
from .native_binding_transfer import TRANSFER, exercise
from .native_encounter import CAST, FEELING, HOBBY, MEAL, OBJECT, PLACE
from .reading_replay import norm
from .timeline import batch_text

SPOKEN = "n1_native_binding_spoken"
SOURCE = ROOT / "data" / "spoken_lessons.json"
SPEC = {
    "where": ("X", "", "L"),
    "route": ("X", "", "L"),
    "verify": ("X", "", "L"),
    "update": ("X", "", "L"),
    "meal": ("T", "", "P"),
    "heard": ("X", "L", "A"),
    "emotion": ("A", "", "N"),
    "scene": ("", "", "A"),
    "parcel": ("X", "", "A"),
    "intention": ("J", "", "A"),
    "preference": ("", "", "J"),
    "choice": ("", "", "J"),
}
# Additional vocabulary shares no dependency on an evaluation module.
VOCAB = {}
for slots, src, extra in [
    (
        "AB",
        CAST,
        "丁雨 柳新 小巫 邵明 董悦 柯盈 李澜 艾华 婷婷 蓓蓓 杨伯 邱姐 大雁 方师傅 王学姐 赵阿姨 陈师兄 梁小宛",
    ),
    (
        "XY",
        OBJECT,
        "铁皮盒 滑雪板 陀螺 铃铛 助听器 发夹 木雕 衣架 空水瓶 充电头 布包 饭卡 教材 手套 棋谱 锡纸 风筝 随身听",
    ),
    (
        "LM",
        PLACE,
        "门厅 茶水间 阁楼 设备间 中庭 工作间 训练室 办事处 前台 储物间 北楼 侧门 学生活动中心 电梯间 食堂 体育馆 衣帽间 工作室",
    ),
    (
        "JK",
        HOBBY,
        "练歌 编曲 听故事 缝衣服 打球 涂鸦 练琴 野餐 播音 观鸟 散打 玩魔方 设计衣服 喂鱼 晒太阳 听播客 慢跑 踢球",
    ),
    (
        "P",
        MEAL,
        "烤馕 豌豆饭 南瓜饼 番茄面 麻婆豆腐 豆沙包 凉面 芝麻饼 鸡肉卷 烧饼 鸡肉粥 玉米饼 豆浆油条 蛋黄酥 茄子煲 云吞 烤饼",
    ),
]:
    for slot in slots:
        VOCAB[slot] = (src[0] + " " + extra).split()
VOCAB["N"] = VOCAB["G"] = (
    FEELING + "怅然 窝火 欣慰 苦恼 低落 满意 不安 焦急 烦闷 沮丧 纠结 郁闷 着迷 犹豫 激动 释然".split()
)
VOCAB["T"] = CLOCK + (
    "上星期六晚上",
    "周五清晨",
    "周六中午",
    "上周末傍晚",
    "今天凌晨",
    "前天中午",
    "上个月十号中午",
    "周日夜里",
    "星期四下午",
)
assert set(VOCAB) == set("ABXYLMJKPNGT")


def load_data():
    corpus = json.loads(SOURCE.read_text(encoding="utf8"))
    if set(corpus["variants"]) != set(SPEC):
        raise ValueError("incomplete corpus")
    for cat, surfaces in corpus["variants"].items():
        for side, texts in surfaces.items():
            if side not in ("s", "q") or not texts:
                raise ValueError("missing surface")
            for text in texts:
                required = SPEC[cat][:2] if side == "q" else SPEC[cat]
                if any(x and text.count(x) != 1 for x in required) or (
                    side == "q" and SPEC[cat][2] in text
                ):
                    raise ValueError((cat, side, text))
    return corpus


def draw(r, strings):
    slots = sorted(set("".join(strings)) & VOCAB.keys())
    output = {"": ""}
    for s in slots:
        for _ in range(50):
            if s in "ABXYLMJKP" and r.random() < 0.36:
                # Mix plausible substrings with rare characters so boundaries do
                # not depend on identifiers belonging to the training vocabulary.
                w = "".join(
                    r.choice(r.choice(VOCAB[s]))
                    if r.random() < 0.52
                    else chr(r.randrange(0x4E00, 0x9F00))
                    for _ in range(r.choice((2, 2, 2, 3, 3, 4)))
                )
            else:
                w = r.choice(VOCAB[s])
            if all(not v or (v not in w and w not in v) for v in output.values()) and all(
                w not in t for t in strings
            ):
                output[s] = w
                break
        if s not in output:
            raise RuntimeError("no unique referent")
    return output


def surface(r, s, env, question=False):
    translated = "".join(env.get(c, c) for c in s)
    pre = r.choice(
        (
            "",
            "",
            "",
            "",
            "",
            "聊到这儿，",
            "其实吧，",
            "还有件事，",
            "等会儿，",
            "想起来了，",
            "对哦，",
            "刚才路上一直在想，",
            "说到这个我想起来，",
            "嗯…",
            "我想说的是，",
            "换个说法，",
        )
    )
    post = (
        r.choice(("", "", "。", "啊", "呀", "呢", "嘛", "～", "！", "来着"))
        if not question
        else r.choice(("？", "？", "呢", "来着", "呀", "", "呢？", "，还记得吗？", "，简短点"))
    )
    return pre + translated + post


def example(corpus, r, cat):
    variants = corpus["variants"][cat]
    e, q = r.choice(variants["s"]), r.choice(variants["q"])
    env = draw(r, [e, q])
    key, mod, value = (env[t] for t in SPEC[cat])
    field = "where" if cat in ("verify", "update", "route") else cat
    more = (("where", env["Y"], "", value),) if cat == "route" else ()
    return (
        (surface(r, e, env), ((field, key, mod, value), *more)),
        (surface(r, q, env, True), ((field, key, mod, ""),)),
    )


def augment(corpus, r, index, seed):
    # Keep both source distributions and both-slot learning. A pair of
    # unsupported messages carries no query or write label.
    families = tuple(SPEC)
    fresh = [example(corpus, r, r.choice(families)) for _ in range(10)]
    reject = []
    for _ in range(4):
        texts = r.sample(corpus["nonfacts"], 2)
        reject.append(tuple((surface(r, s, draw(r, [s])), ()) for s in texts))
    # Use near-identical messages for asserted facts and a quotation, doubt,
    # or a retraced interpretation. The entire event stays in the input.
    near = []
    for src, _ in fresh[:2]:
        text = src[0].rstrip("。！")
        negative = r.choice(
            (
                f"把这句话翻译成日语：{text}",
                f"「{text}」这个句子通顺吗？",
                f"假设{text}，你会怎么办？",
                f"我没说过“{text}”。",
                f"{text}——这是个例句。",
                f"这话未必属实：{text}",
                f"刚才那句“{text}”是我编的。",
            )
        )
        near.append((src, (negative, ())))
    return (
        fresh
        + reject
        + near
        + [exercise(r) for _ in range(4)]
        + [synthetic(r) for _ in range(2)]
        + [initial(2 * index + k, seed) for k in range(2)]
    )


def train(steps=6500, seed=453271):
    r = Random(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    path = ROOT / "adapters" / (SPOKEN + ".pt")
    report = ROOT / "results" / ("train_" + SPOKEN + ".json")
    if path.exists() or report.exists():
        raise FileExistsError(path)
    parent = ROOT / "adapters" / (TRANSFER + ".pt")
    saved = torch.load(parent, map_location="cpu", weights_only=True)
    ledger = set(saved["examples"])
    if sha256("".join(sorted(ledger)).encode()).hexdigest() != saved["meta"]["ledger"]:
        raise ValueError("parent ledger")
    for name, sha in saved["meta"]["sources"].items():
        if digest(ROOT / name) != sha:
            raise ValueError(name)
    corpus = load_data()
    net = Binder.load(TRANSFER).train()
    opt = torch.optim.AdamW(net.parameters(), lr=0.00048, weight_decay=0.007, foreach=False)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=0.000035)
    log = []
    checks = Counter()
    for step in range(1, steps + 1):
        lessons = augment(corpus, r, step, seed)
        rows = [annotated(row) for pair in lessons for row in pair]
        texts, labels = zip(*rows, strict=True)
        ledger.update(sha256(norm(t).encode()).hexdigest() for t in texts)
        ids = batch_text(texts)[0]
        if ids.shape[1] > 96:
            raise ValueError("oversized example")
        target = torch.tensor(labels)
        ids.masked_fill_((torch.rand(ids.shape) < 0.031) & (ids >= 8), 3)
        mode, fields, span = net(ids)
        cls = F.cross_entropy(mode, target[:, 0]) + F.cross_entropy(
            fields.flatten(0, 1), target[:, 1:3].flatten()
        )
        local = F.cross_entropy(span.flatten(0, 1), target[:, 3:].flatten(), reduction="none")
        # Missing arguments are common and easy. Increase emphasis on
        # boundaries with an actual referent; keep unanswerable supervision.
        weights = 1 + target[:, 3:].flatten().ne(0).float() * 2
        loss = cls + 3.5 * (weights * local).sum() / weights.sum()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1, error_if_nonfinite=True)
        opt.step()
        sched.step()
        with torch.no_grad():
            pred = torch.cat((mode.argmax(1)[:, None], fields.argmax(2), span.argmax(2)), dim=1)
            checks["count"] += len(texts)
            checks["complete"] += int(pred.eq(target).all(1).sum())
            checks["none"] += int(target[:, 0].eq(0).sum())
            checks["mistaken_writes"] += int((target[:, 0].eq(0) & pred[:, 0].eq(2)).sum())
        if step % 250 == 0 or step == steps:
            log.append(dict(step=step, loss=round(loss.item(), 6), **checks))
            print(log[-1], flush=True)
            checks.clear()
    meta = dict(
        name=SPOKEN,
        steps=steps,
        seed=seed,
        seen=len(ledger),
        ledger=sha256("".join(sorted(ledger)).encode()).hexdigest(),
        parent=digest(parent),
        sources={
            **saved["meta"]["sources"],
            Path(__file__).name: digest(Path(__file__)),
            SOURCE.relative_to(ROOT).as_posix(): digest(SOURCE),
        },
        teacher=corpus["local"],
        trainable=sum(p.numel() for p in net.parameters()),
        log=log,
    )
    with path.open("xb") as f:
        torch.save(
            dict(
                model=net.state_dict(),
                layout=(ROLES, FIELDS, SLOTS, SPANS),
                meta=meta,
                examples=sorted(ledger),
            ),
            f,
        )
    report.write_text(json.dumps(dict(meta, sha256=digest(path)), indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    train()

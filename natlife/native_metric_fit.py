"""Contrastive address calibration on synthetic, minimally different nouns.

Only similarities are optimized. The parser, evidence classifier, generation
and forgetting functions remain fixed. Matched and mismatched pairs come
from the same sentences with independently sampled destinations.
"""

import gc
import json
from hashlib import sha256
from pathlib import Path
from random import Random
from time import monotonic

import torch
from torch.nn import functional as F

from .native_alignment_probe import inputs as transfer
from .native_balance_cases import inputs as temporal
from .native_confirm_cases import inputs as assertions
from .native_evidence_cases import inputs as evidence
from .native_metric import NAME, Metric
from .native_metric_cases import inputs as test
from .native_phase import PhaseTrace
from .native_plastic import MARGIN
from .native_trace import DIM, batch
from .native_trace_fit import (
    REPORT,
    ROOT,
    STORE,
    base,
    digest,
    fingerprint,
    write_report,
)
from .native_trace_probe import pairs
from .native_visit_cases import inputs as visit

SEED = 633919
SEALED = "47db2cc89f2c548cc6245517776da1c8618678f626b4274536d722bc2064c121"


def blocked():
    xs = {
        fingerprint(t) for gen in (transfer, temporal, assertions, evidence, visit, test) for t in gen()
    }
    xs.update(fingerprint(t) for _, _, _, q, ev, _ in pairs() for t in [q, *ev])
    return xs


def sample(r):
    pick = lambda s: r.choice(s.split())
    prefix = pick(
        "水晶 飘雪 北海 复古 祖传 大号 绿色 牛仔 轻薄 冬季 皮革 粉色 金属 彩虹 桃木 黑白 跑步 速写 刺绣 手工 纯棉 迷你 蓝牙 旅行 羊毛 深红 羊绒 红叶 运动 珊瑚 火车 贝壳 静音 雪花 礼品 奥运 松木 原木 全新 铜制"
    )
    head = pick(
        "耳环 火柴 雨伞 口琴 铜锣 书签 眼镜 滑板 旗子 笛子 木琴 笔筒 手套 手表 钥匙 护膝 机器 猫咪 钟表 吉他 卡片 帽子 衣服 鼠标 宝剑 窗帘 灯泡 运动鞋 自行车 水彩笔 电风扇 望远镜 红领巾 指南针 计算器 口风琴 保温杯"
    )
    attr = pick("大 小 新 旧 长 短 蓝 红 紫 黑 灰 黄 青 胖 圆 方 多 双 单") if r.random() < 0.5 else ""
    suffix = pick("架 盒 袋 扣 套 绳 包 盖 座 壳 板 钩 柜 带 托 灯 罐 架 把 针 托 线 环 杆 网 链 球 筒")
    a = r.choice(("", prefix, prefix, prefix)) + attr + head
    style = r.randrange(8)
    if style < 3:
        b = a + suffix
    elif style == 3:
        b = a + a[-1]
    elif style == 4:
        a, b = a + suffix, a + pick("罩 杯 夹 把 杆 托 布 框 箱")
    elif style == 5:
        i = r.randrange(len(a))
        b = (
            a[:i]
            + pick(
                "高 大 黄 蓝 旧 圆 白 左 快 皮 手 香 软 大 银 玉 新 多 小 重 金 红 木 快 布 粉 明 黑 瓷 青 铁"
            )
            + a[i + 1 :]
        )
    elif style == 6:
        i = r.randrange(len(a) - 1)
        b = a[:i] + a[i + 1] + a[i] + a[i + 2 :]
    else:
        b = prefix + a
    loc = r.sample(
        "仓库 床头柜 二楼 衣柜里 东门 卧室 桌子上 车房 水池边 阳台 书桌上 走廊 教室 房间里 学校 南边 书店 院子里 电梯口 车库 大厅 厨房 沙发上 门口 西边 书包里 自习室 实验室 架子上 货架上 西院".split(),
        2,
    )
    e = pick(
        "我把X放在L了。 X就在L。 X还在L，刚检查过。 我把X留在L了。 X这会儿在L。 刚刚找到X了，在L。 X放在L啦。"
    )
    q = pick(
        "上哪里去找X？ 你记得X在哪吗？ 我的X去哪儿取？ 我去哪里拿X？ 到什么地方能找到X？ 去哪里能看见X？ X的位置你记得吗？"
    )

    def pair(x, l):
        return e.replace("X", x).replace("L", l), q.replace("X", x)

    if a != b:
        return (*pair(a, loc[0]), *pair(b, loc[1]))


def corpus(count, r, protected):
    result = []
    ledger = set()
    while len(result) < count:
        xs = sample(r)
        if xs is None:
            continue
        values = {fingerprint(t) for t in xs}
        if protected & values or ledger & values or len(values) != 4:
            continue
        ledger.update(values)
        result.append(xs)
    return result, ledger


@torch.no_grad()
def encode(tok, net, groups):
    parts = []
    for i in range(0, len(groups), 32):
        texts = [t for group in groups[i : i + 32] for t in group]
        parts.append(net(batch(tok, texts)).cue[:, 0].contiguous())
        if i % 2048 == 0:
            print("encoded", i, flush=True)
    return torch.cat(parts).reshape(-1, 4, DIM)


def contrasts(x):
    # Two ways to phrase the same key. Two near-misses between distinct
    # entities, including a write-write contrast to avoid destructive reuse.
    return (
        x[:, [0, 2, 0, 2, 0, 1]].flatten(0, 1),
        x[:, [1, 3, 3, 1, 2, 3]].flatten(0, 1),
        torch.tensor([1, 1, 0, 0, 0, 0]).repeat(len(x)).bool(),
    )


@torch.no_grad()
def report(metric, data):
    x, y, match = data
    z = F.cosine_similarity(x, y) if metric is None else metric(x, y)
    yes = z[match]
    no = z[~match]
    return dict(
        same=len(yes),
        different=len(no),
        miss=int((yes < MARGIN).sum()),
        false=int((no >= MARGIN).sum()),
        positive_mean=round(float(yes.mean()), 6),
        negative_mean=round(float(no.mean()), 6),
    )


def fit(train, valid, rank, steps):
    m = Metric(rank)
    groups = [dict(params=[m.scale], lr=0.038)]
    if m.factor is not None:
        groups.append(dict(params=m.factor.parameters(), lr=0.006))
    opt = torch.optim.AdamW(groups, weight_decay=0.004)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    gen = torch.Generator().manual_seed(SEED + 97)
    history = [dict(step=0, **report(m, valid))]
    for i in range(1, steps + 1):
        src = train[torch.randint(len(train), (64,), generator=gen)]
        x, y, match = contrasts(src)
        # Modest acoustic noise approximates slight soft-boundary shifts.
        noise = torch.randn(y.shape, generator=gen) * (0.055 / DIM**0.5)
        d = m.energy(x, y + noise)
        # P(match)=exp(-d); robust positive loss limits effects from outright
        # parser failures. The log1p form keeps negative gradients finite.
        pos = torch.log1p(8 * d[match]) / 8
        neg = -torch.log((-torch.expm1(-d[~match])).clamp_min(1e-7))
        loss = pos.mean() + neg.mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 2.0, error_if_nonfinite=True)
        opt.step()
        schedule.step()
        if i % 400 == 0 or i == steps:
            history.append(dict(step=i, loss=round(float(loss.detach()), 6), **report(m, valid)))
            print(rank, history[-1], flush=True)
    return m, dict(
        history=history,
        parameters=sum(p.numel() for p in m.parameters()),
        mean_scale=float(F.softplus(m.scale.detach()).mean()),
    )


def main(steps=1200, draws=8192):
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.manual_seed(SEED)
    start = monotonic()
    out = STORE / (NAME + ".pt")
    path = REPORT / (NAME + ".json")
    if out.exists() or path.exists():
        raise FileExistsError(out)
    sources = {
        n: digest(ROOT / n)
        for n in (
            Path(__file__).name,
            "native_metric_cases.py",
            "native_metric.py",
            "native_plastic.py",
            "native_phase.py",
            "native_trace.py",
            "native_revisit.py",
            "native_trace_fit.py",
        )
    }
    if sources["native_metric_cases.py"] != SEALED:
        raise ValueError("changed new tests")
    protected = blocked()
    r = Random(SEED)
    train, ledger = corpus(draws, r, protected)
    valid, other = corpus(1024, r, protected | ledger)
    if ledger & other or protected & (ledger | other):
        raise ValueError("held-out contamination")
    ck = STORE / "native_trace_v10.pt"
    cfg = json.loads((REPORT / "native_trace_fit_v10.json").read_text(encoding="utf8"))
    if digest(ck) != cfg["sha256"] or any(
        digest(ROOT / k) != h for k, h in cfg["info"]["training_inputs"].items()
    ):
        raise ValueError("v10 drift")
    tok, net, _ = base(PhaseTrace)
    state = torch.load(ck, map_location="cpu", mmap=True, weights_only=True)
    if state["info"] != cfg["info"]:
        raise ValueError("inconsistent metadata")
    net.load_state_dict(state["state"], strict=True)
    del state
    gc.collect()
    net.eval().requires_grad_(False)
    data = encode(tok, net, train + valid)
    val = contrasts(data[draws:])
    init = report(None, val)
    print("cosine", init, flush=True)
    ranks = dict(scalar=0, metric=24)
    stats = {}
    weights = {}
    for name, rank in ranks.items():
        model, stats[name] = fit(data[:draws], val, rank, steps)
        weights[name] = model.state_dict()
    with out.open("xb") as f:
        torch.save(dict(parent=cfg["sha256"], weights=weights, inputs=sorted(ledger), cases=SEALED), f)
    corpus_hash = sha256(json.dumps(train, ensure_ascii=False).encode()).hexdigest()
    write_report(
        path,
        dict(
            parent=cfg["sha256"],
            sources=sources,
            seed=SEED,
            draws=draws,
            training=len(ledger),
            comparison_pairs=draws * 6,
            steps=steps,
            excluded=len(protected),
            test_overlap=len(ledger & protected),
            validation_overlap=len(ledger & other),
            validation_v10=init,
            ranks=ranks,
            results=stats,
            sha256=digest(out),
            training_digest=corpus_hash,
            seconds=round(monotonic() - start, 2),
        ),
    )


if __name__ == "__main__":
    main()

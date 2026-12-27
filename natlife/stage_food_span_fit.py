"""Fit the small food-object locator on synthetic compounds and distractors."""
import argparse
from hashlib import sha256
from random import Random
from time import monotonic

import torch
from torch.nn import functional as F

from .concept_train import ROOT
from .continual import digest
from .stage_food_span import SCHEMA, Encoder
from .verbatim import encode

FOODS = ("锅贴 饺子 饭团 饭团 蛋糕 面包 奶酪 苹果 香蕉 橙子 葡萄 草莓 西瓜 桃子 梨 米饭 面条 炒饭 炒面 粥 汤 水饺 包子 馒头 烧饼 煎饼 面包片 饼干 薯片 花生 核桃 瓜子 糖果 巧克力 冰激凌 布丁 果冻 酸奶 牛奶 豆浆 咖啡 红茶 果汁 鱼 烤鱼 小鱼干 鸡腿 烤肉 香肠 鸡蛋 卤蛋 蛋挞 桃酥 麻薯 粽子 汤圆 春卷 煎饺 生煎 小笼包 馅饼 油条 海苔 水果 点心 零食 菜 蔬菜").split()
HELD = ("披萨 汉堡 烩饭 杂酱面 花卷 碗糕 米饼 酥糖 奶贝 肉脯 鸭脖 薯塔 芋圆 甜筒 芝士 三明治 鱼丸 虾滑 蟹棒".split())
PERSON = "他 她 它 我 你 小明 小光 阿俞 小葵 晨阳 子宸 妹妹 姐姐 弟弟 哥哥 朋友 同学 那位 这个孩子".split()
SAY = "说 说过 刚说 还说自己 告诉我 跟我讲 提到 表示 亲口说".split()
WANT = "想吃 想尝 想要 想吃点 想尝尝 很想吃 要吃 来一口".split()
NEG = "不想吃 不要了 不想尝 不吃了 不喜欢吃".split()


def p(r, xs):
    return r.choice(xs)


def row(r, held=False):
    pool = HELD if held else FOODS
    actor, reporter, food = p(r, PERSON), p(r, PERSON), p(r, pool)
    amount = r.choice(("", "", "一口", "一点", "一份", "半块", "两口"))
    kind = r.random()
    if kind < .45:
        verb = p(r, WANT)
        lead = f"{reporter}{p(r, SAY)}"
        body = f"{actor}{verb}{amount}" if amount else f"{actor}{verb}"
        core = lead + body + food
    elif kind < .72:
        verb = p(r, NEG)
        core = f"{reporter}{p(r, SAY)}{actor}{verb}{food}"
    elif kind < .88:
        core = f"我替{actor}{p(r, ('要', '留', '分', '拿'))}{amount}{food}"
    else:
        # A stray mention without a role/object may be food or may be clutter.
        core = p(r, ("我喜欢" + food, "昨天买了" + food, "今天天气不错", "她说她想吃一点", "我不太确定"))
    lead = p(r, ("", "", "", "刚才", "其实", "听说", "对了", "而且"))
    tail = p(r, ("", "。", "呀", "呢", "啊", "！"))
    text = lead + core + tail
    local = text.find(food) if food in text and kind < .88 else -1
    if local < 0:
        return text, (0, 0)
    return text, (local + 1, local + len(food))


def sample(r, n, held=False):
    rows = []
    while len(rows) < n:
        text, (a, b) = row(r, held)
        if 0 < len(text) <= 94:
            rows.append((text, a, b))
    return rows


def fit(tag, steps, batch, seed):
    if not tag.isalnum() or steps < 100 or batch < 8:
        raise ValueError("invalid configuration")
    path = ROOT / "adapters" / ("n1_food_span_" + tag + ".pt")
    report = ROOT / "results" / ("train_n1_food_span_" + tag + ".json")
    if path.exists() or report.exists():
        raise FileExistsError(tag)
    torch.manual_seed(seed)
    r = Random(seed)
    net = Encoder()
    opt = torch.optim.AdamW(net.parameters(), lr=.0024, weight_decay=.004)
    decay = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=.00012)
    h, history, start = sha256(), [], monotonic()
    for step in range(1, steps + 1):
        rows = sample(r, batch)
        ids = encode([x[0] for x in rows])
        ids[(torch.rand(ids.shape) < .02) & ids.ne(0)] = 1
        a, b = net(ids)
        want_a = torch.tensor([x[1] for x in rows])
        want_b = torch.tensor([x[2] for x in rows])
        loss = F.cross_entropy(a, want_a) + F.cross_entropy(b, want_b)
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.5, error_if_nonfinite=True); opt.step(); decay.step()
        h.update(repr(rows).encode())
        if step in (1, steps) or step % 250 == 0:
            history.append((step, round(float(loss.detach()), 5), round(monotonic() - start, 2)))
            print(history[-1], flush=True)
    net.eval()
    val = sample(Random(seed + 1), 240)
    hold = sample(Random(seed + 2), 200, held=True)
    def score(data):
        ok = 0
        out = []
        ids = encode([x[0] for x in data])
        a, b = net(ids)
        for (text, wa, wb), aa, bb in zip(data, a, b, strict=True):
            ga, gb = int(aa.argmax()), int(bb.argmax())
            ok += ga == wa and gb == wb
            if ga != wa or gb != wb: out.append(dict(text=text, want=[wa, wb], got=[ga, gb]))
        return dict(ok=ok, total=len(data), errors=out[:40])
    validation, heldout = score(val), score(hold)
    with path.open("xb") as out:
        torch.save(dict(schema=SCHEMA, model=net.state_dict()), out)
    result = dict(checkpoint=path.name, sha256=digest(path), steps=steps, batch=batch,
                  seed=seed, parameters=sum(x.numel() for x in net.parameters()),
                  row_sha256=h.hexdigest(), validation=validation, heldout=heldout,
                  sources={p: digest(ROOT / p) for p in ("stage_food_span.py", "stage_food_span_fit.py", "verbatim.py")},
                  scope="Synthetic object locator only; held-out food words test character transfer, not general semantics.")
    with report.open("x", encoding="utf8") as out:
        import json
        json.dump(result, out, indent=2, ensure_ascii=False); out.write("\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("tag"); ap.add_argument("--steps", type=int, default=1700)
    ap.add_argument("--batch", type=int, default=64); ap.add_argument("--seed", type=int, default=56901)
    args = ap.parse_args(); torch.set_num_threads(1); torch.set_num_interop_threads(1)
    fit(**vars(args))

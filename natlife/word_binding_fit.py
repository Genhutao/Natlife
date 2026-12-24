"""Learn compact naming utterances while replaying previous scenes with other meanings."""

import json
from collections import Counter
from hashlib import sha256
from pathlib import Path
from random import Random
from time import monotonic

import torch
from torch.nn import functional as F

from .concept_train import ROOT
from .continual import digest
from .neural_dialogue import restore
from .word_pairs_fit import BASE, build
from .word_pairs_fit import NAME as PARENT
from .word_use import ACTIONS, COUNTS, Words
from .word_use_course import examples, normalize
from .word_use_fit import (
    SOCIAL_DEV,
    TASK_DEV,
    development,
    evaluate,
    moments,
    pack,
    sounds,
)

NAME = "n1_word_binding"


def pairs(r):
    pick = lambda s: r.choice(s.split("|"))
    syllables = "咚叮喔哦呼哒汪猫呱吱唧哞嘿嘻喵叽豚咪呜嗷噗噜咕叮哈咩咻嘎叭喂啾喵咪汪"
    front = pick(
        "|||||||麻烦|不对，|换个称呼，|请|你就|你|你可以|记得|不如|要不|以后|这里|你以后|现在|就|从现在起|直接|这次"
    )
    tail = pick(
        "||||吧|吧|吧|哦|呀|呀|啊|啦|就行啦|就好啦|就成|就行|可以啦|可以吗|行不行|嘛|行么|好么|怎么样|如何|好了|吧！|呗|好不好|行不|喔"
    )
    chars = "彭任梁吴于叶梅韩王陈郭唐沈何朱张孙李夏宁陆苏管路依晨娟一骏海姬斐林佳陈海茉千桐沐风静清晨米夕南薇瞳容西许眉湖桑冬洋君雨仓淡帆长叶羽越乐响明荷远乔慕方纯心初青草北冬圆园竹桃杏云启安佳思秋忆溪绮炎夏慈默雪木松雾山晴紫蓝绿黄白黑"
    random = "".join(r.choice(chars) for _ in range(r.choice([1, 2, 2, 2, 3, 3, 4])))
    name = r.choice(
        [
            random,
            r.choice(syllables) * 2,
            r.choice(syllables) * 2,
            pick("大|小|老|阿|胖|乖|超级|白|大大|萌|咸|甜|红|小小")
            + pick(
                "麻花|豆沙|冬瓜|菠菜|布丁|糖果|冰棍|瓜子|木瓜|甜瓜|西瓜|花生|松鼠|甜甜圈|海豚|石榴|葡萄|面团|橘子|地瓜|蜜瓜|黄瓜|土豆|鹌鹑|青蛙|芒果|鱼|兔子|蓝莓|草莓|天才|奶茶|金鱼|麻雀|汤圆|熊猫|青瓜|布偶|春笋|番薯|南风|杨梅|星星|树苗|奶猫|水母|花猫|奶狗|小鸭"
            ),
        ]
    )
    for t in (
        front + pick("叫我|喊我|叫我|叫我|称呼我为|喊我一声|管我叫|叫我一声") + name + tail,
        pick(
            "||嗨，|你好，|认识你很高兴，|大家好，|那就这样吧，|我先介绍下，|不对，|顺便说一下，|你好呀，"
        )
        + pick("我叫|我叫|我叫|我叫做|我的名字是|叫我|我名字叫")
        + name
        + pick(
            "，很高兴认识你|，认识你真开心|，认识你可真好|，认识你我很开心|，很开心能认识你|，认识你特别高兴|，认识你挺开心的|，你叫什么|，咱们认识一下|，你呢|，有什么事找我|，认识你真高兴|，我很高兴见到你|，以后请多指教|，记住了吗|，交个朋友吧|，幸会|，好久不见|，你好呀|，认识你很快乐"
        ),
    ):
        if t.count(name) == 1:
            yield t, "my_name", name
    yield (
        pick(
            "我|先前我|前面我|刚才我|我刚刚|我原来|我之前|我刚|刚刚我|我上一句|我记得我|之前我|我一开始|我那时|我刚才|上次我"
        )
        + pick("希望你|是让你|要你|让你|让你|请你|要求你|让你以后|说让你|说要你")
        + pick("叫我|喊我|称呼我|管我叫")
        + pick(
            "什么|什么来着|什么呢|什么名字|啥名字|什么名|啥|啥来着|哪个昵称|什么啊|什么称呼|啥称呼|什么呀"
        )
        + pick("||呀|啊|呢|来着|你记得吗|你还记得吗|么"),
        "ask_my_name",
        "",
    )
    for x in (
        pick(
            "你刚才叫我什么事|刚才为什么喊我|我叫你读一遍|我刚才让你做什么|我上次叫你干什么|我叫你说话|我叫你叫我了吗|谁叫你的名字|你自己叫什么来着|刚才你说自己叫什么|我想做之前那一道|我想再试试上次的题|我想重做上一题|我叫你干嘛了|我是让你喊他什么|她叫我去买东西|我是叫你叫她吗|我想再做前面的题目|我刚才让你算的那题|之前的题我想做下|上道题怎么做|我想试一下刚才那题|上一题我还不会|之前那题怎么写|我要再试试刚才那道题|让我再做一次上题|刚才那道题我想再算一次|这道题我还想再做一下"
        ),
        pick(
            "你叫|她叫|我问她为什么叫我|我不是叫|不要喊我|别叫我|别叫我一声|别喊我|为什么叫我|为什么喊我|不许叫我|别管我叫|你为什么叫我|你叫我干什么啊，|小猫名字叫|那只小鸭叫|我的猫叫|它叫|朋友叫|小猫叫|我叫她|我叫他|我叫它|我叫你|我想听你学"
        )
        + name
        + tail,
    ):
        yield x, "pass", ""


def signature(rows):
    return sha256(json.dumps(rows, ensure_ascii=False).encode()).hexdigest()


def make(old, prior, seed, n):
    train, orig, held = build(prior["seed"], prior["draws"], old)
    if signature(train) != prior["inputs"]:
        raise ValueError("parent input drift")
    blocked = {normalize(t) for t, *_ in train + orig + held}
    blocked.update(normalize(t) for t, a, w in examples())
    blocked.update(normalize(t) for t in SOCIAL_DEV + TASK_DEV)
    blocked.update(normalize(t) for d in (sounds, moments) for s in d.values() for t in s.split("|"))
    r = Random(seed)
    extra = {}
    for _ in range(n):
        for t, a, w in pairs(r):
            k = normalize(t)
            if not k or k in blocked:
                continue
            i = t.index(w) if w else -100
            j = i + len(w) - 1 if w else -100
            if k in extra and extra[k][2] != ACTIONS.index(a):
                del extra[k]
                blocked.add(k)
                continue
            extra[k] = (t, r.randrange(2), ACTIONS.index(a), COUNTS.index("none"), i, j)
    extra = list(extra.values())
    r.shuffle(extra)
    return train + extra[1200:], orig, held, extra[:1200]


def run(seed=557810, draws=5600, steps=1500):
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.manual_seed(seed)
    target = ROOT / "adapters" / (NAME + ".pt")
    report = ROOT / "results" / ("train_" + NAME + ".json")
    if target.exists() or report.exists():
        raise FileExistsError(target)

    def config(k):
        v = json.loads((ROOT / "results" / ("train_" + k + ".json")).read_text(encoding="utf8"))
        if digest(ROOT / "adapters" / (k + ".pt")) != v["sha256"] or any(
            digest(ROOT / n) != h for n, h in v["sources"].items()
        ):
            raise ValueError("parent drift")
        return v

    old, prior = config(BASE), config(PARENT)
    rows, orig, held, fresh = make(old, prior, seed, draws)
    val = [pack(g) for g in (orig, held, fresh)]
    x, o, c, y = pack(rows)
    model = Words.load(PARENT)
    opt = torch.optim.AdamW(model.parameters(), lr=0.00039, weight_decay=0.004)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=0.000035)
    first = prior["training"]
    start = monotonic()
    hist = []
    for step in range(1, steps + 1):
        model.train()
        j = torch.cat(
            (
                torch.randint(len(rows), (64,)),
                torch.randint(first, len(rows), (24,)),
                torch.randint(min(6000, first), (16,)),
            )
        )
        width = int(x[j].ne(0).sum(1).max())
        z = model(x[j, :width], o[j, :width], c[j])
        loss = sum(
            F.cross_entropy(v, t, reduction="sum") / t.ne(-100).sum().clamp_min(1)
            for v, t in zip(z, y[j].T, strict=True)
        )
        # Compare with the strongest rival, with the same margin for all classes.
        truth = y[j, 0]
        top, ids = z[0].topk(2, -1)
        other = torch.where(ids[:, 0] == truth, top[:, 1], top[:, 0])
        loss = loss + 0.25 * (4.0 + other - z[0].gather(1, truth[:, None])[:, 0]).relu().mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        sched.step()
        if step in (1, steps) or step % 500 == 0:
            status = dict(
                step=step, seconds=round(monotonic() - start, 2), sets=[evaluate(model, v) for v in val]
            )
            hist.append(status)
            print(status, flush=True)
    package = restore(PARENT)
    package["model"] = model.state_dict()
    with target.open("xb") as f:
        torch.save(package, f)
    dev = development(Words.load(NAME))
    print(dev, flush=True)
    info = dict(
        scope=prior["scope"],
        seed=seed,
        draws=draws,
        steps=steps,
        training=len(rows),
        reader=prior["reader"],
        voice=prior["voice"],
        inputs=signature(rows),
        counts=Counter(ACTIONS[i] for t, s, i, *_ in rows),
        history=hist,
        development=dev,
        sources={**prior["sources"], Path(__file__).name: digest(Path(__file__))},
        parent=prior["sha256"],
        sha256=digest(target),
    )
    with report.open("x", encoding="utf8") as f:
        json.dump(info, f, ensure_ascii=False, indent=2, allow_nan=False)


if __name__ == "__main__":
    run()

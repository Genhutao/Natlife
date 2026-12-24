"""Continue word-use training with compact contrasts and matched names."""

import json
from collections import Counter
from hashlib import sha256
from pathlib import Path
from random import Random
from time import monotonic

import torch
from torch.nn import functional as F

from .neural_dialogue import restore
from .word_use import ACTIONS, COUNTS, Words
from .word_use import NAME as BASE
from .word_use_course import examples, normalize
from .word_use_fit import (
    ROOT,
    SOCIAL_DEV,
    TASK_DEV,
    dataset,
    development,
    digest,
    evaluate,
    moments,
    pack,
    sounds,
)

NAME = "n1_word_pairs"


def minimal(r):
    pick = lambda s: r.choice(s.split("|"))
    chars = "兰上山风叶心雨依可庆兴千语凝水青碧金桂菊莲喜爱雾木冰白立荷红果婉左陶小程黄郑乐月石流如树京燕星落粒荔王李天空月夜街桥仙梧雨枫雪樱春柚子江玻禾日丰银蓝秋朱云蓉蜜陆光竹鹿猫熊白鸟梅元印风虹林南北晨霜宁欣海"
    sound = pick(
        "喵|汪|嘎|呜|喔|哈哈|嘟|咚|啵|猫|咪|咩|啾|叽|哞|嗷|叮|咕|哒|茉|呦|喔|呼|泡|呵|嘿|小|水|喜"
    )
    random = "".join(r.choice(chars) for _ in range(r.choice([1, 2, 2, 2, 3, 3, 4])))
    word = r.choice(
        [
            random,
            random,
            sound * 2,
            pick("小|大|阿|老|萌|蓝|紫|胖|白|灰|栗")
            + pick(
                "木瓜|蜜桃|西瓜|猫咪|米粒|薯片|饺子|小林|桃花|苹果|梨子|饼干|狗狗|布丁|草莓|企鹅|果|果子|狐狸|团子|豆子|棉花|气球|花生|学长|猫|松子|喵|橘猫"
            ),
            r.choice(chars) * 2,
        ]
    )
    pre = pick(
        "|||||||||||||不，|欸，|我说|以后|哦对了，|说错了，|其实|嗯，|你听，|等等，|对啊，|我是说，|刚才说错啦，|还是|那就|哎呀|哈，|现在"
    )
    end = pick(
        "||||||||！|。|啊|哇|喔|喽|呢|吗|好不|呗|哦|啦|吧|呀|么|嘛|来着|呀？|来着呢|呀！|行吗|一下"
    )
    for s in (
        pick(
            "我叫|我叫|我叫|我叫|我叫|叫我|叫我|叫我|喊我|请叫我|你叫我|你喊我|你就叫我|我的小名是|我小名叫|我的绰号是|我的昵称叫|我名字是|我名字叫|我的名字叫|我叫做|我才叫|你要叫我|我叫|就叫我|叫我一声|你能喊我|请你喊我|你可以喊我|称呼我为|大家叫我"
        )
        + word
        + pick("|||||||||吧|啊|呗|呀|啦|就好|就好啦|好了|就行|可以吗|怎么样|哦|噢|嘛|！"),
        pick("我叫|叫我|你可以叫我|我的名字是|我小名叫|你以后就叫我")
        + word
        + pick(
            "，认识你真好|，初次见面|，很开心遇到你|，高兴认识你|，请多关照|，很高兴认识你呀|，以后别叫错喔|，我喜欢这名字|，请记好|，记得啦|，你记住了吗|，挺好记的|，你呢|，你叫什么|，咱们交个朋友吧|，你可别忘了|，你喜欢吗|，下次这么喊我"
        ),
    ):
        if (pre + s).count(word) == 1:
            yield pre + s, "my_name", word, "none"
    for s in (
        pick(
            "她叫|他叫|它叫|我朋友叫|我弟叫|我家狗叫|我家小猫叫|小狗叫|猫叫|你叫|我叫他|我叫她|我叫它|我不是叫|他喊我|我不叫|你说你叫|我叫你|我说她叫|你名字叫|我没说我叫|我才不叫|我叫你喊我了吗，|人家叫|我没有叫|我叫过|我说你叫|我想知道你是不是叫"
        )
        + word,
        pick(
            "你叫我干嘛|你喊我干啥|我叫你去买东西|我叫他帮我|我要叫外卖|我叫得不好听|我叫了两声|我叫得太大声|我叫你别做|我叫个车|我叫你学猫叫|我叫你说话了么|我叫你模仿我|我喊了一声|你学会了没|你不是叫|别叫我名字|你刚才叫我为什么|你是叫我吗|我没叫你|你叫我干什么|叫我有事吗|叫我去干嘛|你刚才叫我吗|你刚才说的你自己叫什么|我刚叫你什么来着|我刚才说你叫什么|你刚说你叫什么名字|你自己叫什么|你还记得自己叫啥吗|知道你自己的名字吗|你叫什么|你的昵称|你的外号我记不清了|我叫了一辆出租车|这个题我不会|那题呢|再来一次|下一题不做|先别给我出题|别继续出题"
        ),
    ):
        yield pre + s + end, "pass", "", "none"
    yield (
        pre
        + pick(
            "刚才我说|刚才我讲|我才说|刚才说了|前面我说|我上次说|上次我说|我刚跟你说|我刚刚说|我之前告诉你|我告诉你|我刚说过|我之前说|我刚才说|我刚跟你讲过|我记得我说过"
        )
        + pick("自己|自己|我自己|我的名字|我小名|我|我自己名字")
        + pick("叫什么|叫啥|叫什么名字|叫啥名字|叫啥名|叫的是什么|怎么称呼|名字是啥")
        + end,
        "ask_my_name",
        "",
        "none",
    )
    what = pick("名字|小名|外号|绰号|昵称|代号|称呼|姓名")
    yield (
        pre
        + pick(
            "记得|还记得|你知道|记不记得|记住了|你还记得|你还知道|你会记得|能不能说出|说一下|能否告诉我|再喊一声|说出|刚才说的"
        )
        + pick("我|我的|我的|我的那个")
        + what
        + pick("吗|不|叫啥|是啥|是什么|是哪个|没|么|了吗|来着|叫什么|还记得吗")
        + end,
        "ask_my_name",
        "",
        "none",
    )
    yield (
        pre
        + pick(
            "忘了|请忘记|忘掉|删除|别再记|别再记住|清空|不要记|别记住|别记|不用记得|我想让你忘了|请忘掉|别保留|不要再记着"
        )
        + pick("我|我这个|我的|我的|我的那个|我的这个|我的小|我刚才的|我之前的")
        + what
        + pick("|吧|了|啦|呀|好不好|啊|呗|可以吗|了吧"),
        "erase_my_name",
        "",
        "none",
    )
    head = (
        pick("跟我|和我|你跟我|请跟我|跟着我|你也跟我|和我一起|学我|模仿我|跟我一起")
        + pick("读|说|念|喊|读|念")
        + pick("一下|一遍|一声|一次|一句||")
    )
    t = pre + head + word
    if t.count(word) == 1:
        yield t, "recite", word, "none"
    yield (
        pre
        + pick("再来|再出|再给我|再考我|来|换|你再出|请再来|能再来|可不可以再给我出|再给我出|能不能再出")
        + pick("一|两|三|一|一道|一小|个|道|几|一道新|道新|1|另一个|下一|一道不同的")
        + pick("题|题|题|题目|道题|道题目|新题|练习题|数学题|题吧")
        + end,
        "new_problem",
        "",
        "none",
    )


def build(seed, n, old):
    train, val, ex = dataset(old["seed"], old["draws"])
    if sha256(json.dumps(train, ensure_ascii=False).encode()).hexdigest() != old["inputs"]:
        raise ValueError("parent training drift")
    banned = {normalize(t) for t, a, w in examples()}
    banned.update(normalize(t) for t in SOCIAL_DEV + TASK_DEV)
    banned.update(normalize(t) for d in (sounds, moments) for l in d.values() for t in l.split("|"))
    banned.update(normalize(t) for t, *_ in val)
    banned.update(normalize(t) for t, *_ in train)
    table = {}
    r = Random(seed)
    for _ in range(n):
        for t, a, w, c in minimal(r):
            k = normalize(t)
            if not k or k in banned:
                continue
            labels = a, w, c
            if t in table and table[t] != labels:
                banned.add(k)
            else:
                table[t] = labels
    keys = sorted({normalize(t) for t in table} - banned)
    held = set(r.sample(keys, min(1800, len(keys) // 8)))
    extra = []
    check = []
    for t, (a, w, c) in table.items():
        k = normalize(t)
        if k in banned:
            continue
        s = t.index(w) if w else -100
        e = s + len(w) - 1 if w else -100
        (check if k in held else extra).append(
            (t, r.randrange(2), ACTIONS.index(a), COUNTS.index(c), s, e)
        )
    rows = train + extra
    r.shuffle(rows)
    rows.sort(key=lambda x: len(x[0]))
    if {normalize(x[0]) for x in rows} & {normalize(x[0]) for x in val + check}:
        raise ValueError("overlap")
    return rows, val, check


def run(seed=758552, n=5500, steps=2250):
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.manual_seed(seed)
    target = ROOT / "adapters" / (NAME + ".pt")
    report = ROOT / "results" / ("train_" + NAME + ".json")
    if target.exists() or report.exists():
        raise FileExistsError(target)
    old = json.loads((ROOT / "results" / ("train_" + BASE + ".json")).read_text(encoding="utf8"))
    if digest(ROOT / "adapters" / (BASE + ".pt")) != old["sha256"] or any(
        digest(ROOT / k) != h for k, h in old["sources"].items()
    ):
        raise ValueError("parent")
    train, val, check = build(seed, n, old)
    print(len(train), len(val), len(check), flush=True)
    model = Words.load()
    x, o, c, y = pack(train)
    original, new = pack(val), pack(check)
    opt = torch.optim.AdamW(model.parameters(), lr=0.00067, weight_decay=0.008)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=0.00005)
    r = Random(seed)
    hist = []
    start = monotonic()
    for step in range(1, steps + 1):
        model.train()
        # Uniformly expose the shortest examples as well as long contexts.
        if step % 3:
            lo = r.randint(0, len(x) - 5000)
            j = lo + torch.randint(5000, (96,))
        else:
            j = torch.randint(len(x), (96,))
        ncols = int(x[j].ne(0).sum(1).max())
        z = model(x[j, :ncols], o[j, :ncols], c[j])
        a, b, s, e = (
            F.cross_entropy(v, t, reduction="sum") / t.ne(-100).sum().clamp_min(1)
            for v, t in zip(z, y[j].T, strict=True)
        )
        loss = 1.6 * a + 0.6 * b + 0.84 * (s + e)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        scheduler.step()
        if step % 500 == 0 or step in (1, steps):
            row = dict(
                step=step,
                seconds=round(monotonic() - start, 2),
                original=evaluate(model, original),
                fresh=evaluate(model, new),
            )
            hist.append(row)
            print(row, flush=True)
    pkg = restore(BASE)
    pkg.update(model=model.state_dict())
    with target.open("xb") as f:
        torch.save(pkg, f)
    dev = development(Words.load(NAME))
    print(dev, flush=True)
    sources = {**old["sources"], Path(__file__).name: digest(Path(__file__))}
    info = dict(
        scope=old["scope"],
        seed=seed,
        draws=n,
        steps=steps,
        training=len(train),
        reader=old["reader"],
        voice=old["voice"],
        inputs=sha256(json.dumps(train, ensure_ascii=False).encode()).hexdigest(),
        counts=Counter(ACTIONS[i] for t, s, i, *_ in train),
        history=hist,
        development=dev,
        sources=sources,
        parent=old["sha256"],
        sha256=digest(target),
    )
    with report.open("x", encoding="utf8") as f:
        json.dump(info, f, ensure_ascii=False, indent=2, allow_nan=False)


if __name__ == "__main__":
    run()

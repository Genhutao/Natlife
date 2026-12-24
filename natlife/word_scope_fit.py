"""Teach a shared name vs command vs quotation distinction.
This is training data construction, not a runtime text classifier.
"""

import json
from collections import Counter
from hashlib import sha256
from pathlib import Path
from random import Random
from time import monotonic

import torch
from torch.nn import functional as F

from .word_binding_fit import (
    BASE,
    PARENT,
    ROOT,
    development,
    digest,
    evaluate,
    make,
    pack,
    restore,
    signature,
)
from .word_binding_fit import NAME as BEFORE
from .word_scope_cases import all_examples
from .word_use import ACTIONS, Words
from .word_use_course import examples, normalize
from .word_use_fit import SOCIAL_DEV, TASK_DEV, moments, sounds

NAME = "n1_word_scope"


def contrasts(r):
    p = lambda choices: r.choice(choices.split("|"))
    sounds = (
        "哈哈呀哟喵叽吱汪叮咚哒滋嘿嘻咕铃咪丁妞啵咔噗呜啊嘎呵咩啾乐鹿啧喔咯喵咪呱吱汪嘟兔叭滴咻嗷喵呜"
    )
    chars = "南星夏晚许冰雪海风天松香叶丁一阳宁安航马袁封邵李林月石钱王顾周苏红青白蓝竹花沈吴陆齐晗梅岚舟姜西橙云晴子彦之于微若齐书甜心辰水黄羽洛温雨华思庆暮苗桥秋明桃夏林如江北羽初笙亦谷春落冬茗河曲晓江黎时茉舟张木程野豆刘赵易果笑茶洛可言晓桐山苗丝梦暖宁云泽秦语荷玲余"
    fake = "".join(r.choice(chars) for _ in range(r.choice([1, 2, 2, 3, 3, 3, 4])))
    name = r.choice(
        [
            r.choice(sounds) * 2,
            r.choice(sounds) * 2,
            r.choice(sounds) + r.choice(sounds),
            r.choice(sounds) * 3,
            r.choice(sounds) + fake,
            fake,
            fake,
            fake,
            p("小|阿|大|小小|老|胖|蓝|灰|夏天的|白色的|抱抱")
            + p(
                "汤圆|冰球|奶糖|盘子|南风|苹果|甜筒|兔子|面包|冬瓜|猫咪|月亮|十六|咩|喵|猫|狗|鸭|奶猫|小狗|手套|米饭|雪球|泡芙|奶油|鹿鹿|香芋|皮球|雨点|阿文|紫薯|星星|方块|豆浆|新月|太阳|熊猫|小鹿"
            ),
        ]
    )
    lead = p(
        "|||||||||你听好，|你好，|我想说，|那就|提醒一下，|说真的，|没听清呀，|嗨，|唔，|我说啊，|先认识一下，|刚才忘了说，|我来介绍一下，|哦，|哈，|是这样，|嗨呀，|对了，|等下，|先说好，"
    )
    tail = p("|||||||啦|吧|哦|呀|呗|啊|嘛|哟|！|。|呢")
    for start in (
        "我叫",
        "叫我",
        p(
            "称呼我为|你就喊我|可以叫我|大家都喊我|请叫我|你管我叫|我名字是|喊我|你叫我|就叫我|你喊我|我自己的小名叫|名字叫|以后请叫我|以后你喊我|我的小名叫|我的外号叫|你可以喊我|我叫做|我叫|叫我"
        ),
    ):
        t = (
            lead
            + start
            + name
            + r.choice(
                [
                    tail,
                    tail,
                    "",
                    p(
                        "就好|就行|好不好|好了|就可以了|，你记一下|，可别忘了|，很高兴见到你|，见到你真好|，你好呀|，你呢|，终于见到你啦|，下次别喊错了|，你可别记错|，记好啦"
                    ),
                ]
            )
        )
        if t.count(name) == 1:
            yield t, "my_name", name
    for pat in (
        p(
            "我家猫叫|我家的小狗叫|我的狗叫|我家小猫叫|猫的名字叫|我也有一只猫叫|有个同学叫|我哥叫|我姐叫|我妹妹叫|她说她叫|他刚才说他叫|我听见有人叫|我给它起名叫|我要叫她|有人说你叫|你希望我叫你|我想叫你|你刚说你叫|你的小名是|他叫|她叫|它叫|我朋友叫|我给它起了个名字叫"
        ),
        p(
            "我不是叫|有人以为我叫|他以为我叫|我真的不叫|我不是说我叫|我没说过我叫|你别管我叫|我才不叫|怎么会有人认为我叫|你的名字叫|她说我叫|我没说我名字叫|你叫|我叫他|我叫她|我叫它|你是叫|今天我听到有人叫|谁还记得他叫|别再叫我"
        ),
    ):
        yield lead + pat + name + tail, "pass", ""
    yield (
        lead
        + p(
            "刚才我说|我刚刚说|你刚听见我说|之前我说|我刚才说过|我前面说|你记得我说过|我讲过|刚我说|刚才我告诉你|我刚说的|我记得我说过|之前我说过|刚才我介绍|刚才我介绍了|我上条说|上一次我说|我刚才介绍"
        )
        + p("自己|自己|自己的名字|自己的小名|我自己|我|我的名字|我的外号|我的小名")
        + p("叫啥|叫啥名|叫什么|叫什么呀|叫什么名字|是啥|是什么|怎么称呼|叫啥来着")
        + tail,
        "ask_my_name",
        "",
    )
    yield (
        lead
        + p(
            "我前面让你|我刚刚请你|我刚才叫你|我说让你|我让你|记得我让你|知道我让你|我刚让你|我请你|刚才我让你"
        )
        + p(
            "怎么叫我|怎么喊我|喊我啥|叫我啥来着|喊我啥名|管我叫什么名字|喊我什么名字|称呼我为什么|怎么称呼我|叫我什么"
        )
        + tail,
        "ask_my_name",
        "",
    )
    yield (
        lead
        + p(
            "你叫什么|你自己的名字是什么|我让你做什么|怎么不叫我起来|你说你自己叫什么|你刚才跟我说你叫什么|你们怎么称呼她|她的名字叫什么|我叫了份外卖|刚才我说的是你叫什么|我叫你陪我来着|他要我怎么叫他|你能陪我聊聊不|跟我说说话|想和你说几句|不想答题|我说了不用出题|上一题咋做|你先别说话|我叫你去帮忙|你叫我干嘛|我在想她叫什么|刚才我说的是你叫什么|我叫你回答问题了吗|你会学猫叫吗|我想学鸭子叫|我问我自己为什么|请你暂时保持沉默|我让你算什么|我刚刚提到的她叫什么|你名字叫什么呀|我说的那个人叫什么|你自己叫什么|我刚才跟你提到的人叫什么|该叫你什么|陪我聊聊|等下再做|点外卖|喊我去吃饭|为什么叫我回去|我让你再叫一遍了吗"
        )
        + tail,
        "pass",
        "",
    )
    content = r.choice([name, "我叫" + name, "叫我" + name, "我喜欢" + name])
    a, b = r.choice([("", ""), ("“", "”"), ("‘", "’"), ("「", "」")])
    speech = (
        lead
        + p("跟我|和我一起|陪我|跟着我|你跟我|学我|请跟我|请陪我|你学我|你跟着我|你也跟我")
        + p("念|念|读|说|跟读")
        + p("一句|一遍|一声|一次|一下|一小句")
        + p("||：|:")
        + a
        + content
        + b
    )
    if speech.count(content) == 1:
        yield speech, "recite", content
    yield (
        lead
        + p("现在能不能|能不能|再|来吧，|你来|再给我|再给我来|给我|我想再|麻烦再|你能|请你|你来考我，")
        + p("来个|换一个|出道|来道|出个|来一个|给个|换个|出一道|出个小|给一道|出个新")
        + p("题|新题|小题|题目|趣味题|算术题|数学题|练习题|题考考我|题我来做|题让我答答")
        + tail,
        "new_problem",
        "",
    )


def config(name):
    cfg = json.loads((ROOT / "results" / ("train_" + name + ".json")).read_text(encoding="utf8"))
    if cfg["sha256"] != digest(ROOT / "adapters" / (name + ".pt")) or any(
        digest(ROOT / k) != v for k, v in cfg["sources"].items()
    ):
        raise ValueError("parent drift")
    return cfg


def dataset(seed, draws, old):
    train, orig, held, third = make(config(BASE), config(PARENT), old["seed"], old["draws"])
    if signature(train) != old["inputs"]:
        raise ValueError("changed parent samples")
    audit = {normalize(t) for t, a, w in all_examples()}
    familiar = {normalize(t) for t, *_ in train}
    inherited = sorted(audit & familiar)
    excluded = (
        audit | {normalize(t) for t, a, w in examples()} | {normalize(t) for t in SOCIAL_DEV + TASK_DEV}
    )
    excluded.update(normalize(t) for d in (sounds, moments) for ss in d.values() for t in ss.split("|"))
    excluded.update(normalize(t) for t, *_ in orig + held + third)

    # Prior rehearsal included "not an imitation" events as if they
    # necessarily meant "not a name". Suppress ambiguous negatives in
    # this training pass; no input rules are used at prediction time.
    def compatible(row):
        t, ctx, label, *_ = row
        return label != 0 or not t.startswith(
            ("叫我", "我叫", "你叫我", "就叫我", "请叫我", "喊我", "我的名字叫")
        )

    replay = [row for row in train if compatible(row) and normalize(row[0]) not in excluded]
    r = Random(seed)
    table = {}
    for _ in range(draws):
        for text, act, w in contrasts(r):
            key = normalize(text)
            if not key or key in excluded:
                continue
            j = text.index(w) if w else -100
            e = j + len(w) - 1 if w else -100
            if key in table and table[key][2] != ACTIONS.index(act):
                table.pop(key)
                excluded.add(key)
                continue
            table[key] = (text, r.randrange(2), ACTIONS.index(act), 0, j, e)
    keys = sorted(set(table) - familiar)
    split = set(r.sample(keys, 1600))
    extra = []
    new = []
    for k, row in table.items():
        (new if k in split else extra).append(row)
    if {normalize(t) for t, *_ in replay + extra} & excluded:
        raise ValueError("held out input")
    return (
        replay,
        extra,
        [orig, held, third, new],
        dict(
            original=len(train),
            parent_excluded_count=len(inherited),
            excluded_parent_hashes=[sha256(k.encode()).hexdigest() for k in inherited],
        ),
    )


def audit(model, ignore):
    score = Counter()
    errors = []
    for t, act, w in all_examples():
        if sha256(normalize(t).encode()).hexdigest() in ignore:
            continue
        for supported in (False, True):
            expected = "ask_sound" if act == "call" and not supported else act
            x = model.read(t, supported)
            got = (x.action, x.word) if x else ("pass", "")
            score.update(rows=1, right=int(got == (expected, w)))
            if got != (expected, w):
                errors.append((t, supported, expected, *got))
    return dict(score, errors=errors)


def run(seed=343204, steps=1800, draws=6000):
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.manual_seed(seed)
    target = ROOT / "adapters" / (NAME + ".pt")
    report = ROOT / "results" / ("train_" + NAME + ".json")
    if target.exists() or report.exists():
        raise FileExistsError(target)
    old = config(BEFORE)
    train, extra, valsets, counts = dataset(seed, draws, old)
    print(len(train), len(extra), counts["parent_excluded_count"], flush=True)
    model = Words.load(BEFORE)
    val = [pack(g) for g in valsets]
    before = audit(model, counts["excluded_parent_hashes"])
    x, o, c, y = pack(train + extra)
    opt = torch.optim.AdamW(model.parameters(), lr=0.00037, weight_decay=0.006)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=0.000025)
    start = monotonic()
    hist = []
    for step in range(1, steps + 1):
        model.train()
        i = torch.cat(
            [
                torch.randint(len(train), (56,)),
                torch.randint(len(train), len(x), (40,)),
                torch.randint(10000, (8,)),
            ]
        )
        n = int(x[i].ne(0).sum(1).max())
        out = model(x[i, :n], o[i, :n], c[i])
        loss = sum(
            F.cross_entropy(z, t, reduction="sum") / t.ne(-100).sum().clamp_min(1)
            for z, t in zip(out, y[i].T, strict=True)
        )
        for scores, t in zip(out, y[i].T, strict=True):
            top, idx = scores.topk(2, -1)
            alt = torch.where(idx[:, 0] == t, top[:, 1], top[:, 0])
            mask = t.ne(-100)
            margin = (5.0 + alt - scores.gather(1, t.clamp_min(0)[:, None])[:, 0]).relu()
            loss = loss + 0.10 * (margin * mask).sum() / mask.sum().clamp_min(1)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        sched.step()
        if step in (1, steps) or step % 600 == 0:
            point = dict(
                step=step, seconds=round(monotonic() - start, 2), sets=[evaluate(model, x) for x in val]
            )
            print(point, flush=True)
            hist.append(point)
    pkg = restore(BEFORE)
    pkg.update(model=model.state_dict())
    with target.open("xb") as f:
        torch.save(pkg, f)
    check = Words.load(NAME)
    dev = development(check)
    general = audit(check, counts["excluded_parent_hashes"])
    print(dev["rows"], dev["correct"], dev["wrong"][:6], flush=True)
    print(before["right"], general["right"], general["rows"], general["errors"][:4], flush=True)
    metadata = {
        **old["sources"],
        Path(__file__).name: digest(Path(__file__)),
        "word_scope_cases.py": digest(ROOT / "word_scope_cases.py"),
    }
    result = dict(
        scope=old["scope"],
        steps=steps,
        draws=draws,
        seed=seed,
        training=len(train) + len(extra),
        replay=len(train),
        added=len(extra),
        history=hist,
        development=dev,
        new_controls=general,
        before_controls=before,
        materials=counts,
        inputs=signature(train + extra),
        reader=old["reader"],
        voice=old["voice"],
        sha256=digest(target),
        parent=old["sha256"],
        sources=metadata,
    )
    with report.open("x", encoding="utf8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2, allow_nan=False)


if __name__ == "__main__":
    run()

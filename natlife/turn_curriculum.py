"""Chinese turn augmentation for N1. Templates supply training labels, never used to read a session."""

ITEMS = "小刀 照片 电脑 礼物 笔记本 钥匙 手机 衣服 玩具 鞋子 铅笔 日记 文件 纸巾 苹果 西瓜 水果 橙子 钢笔 蛋糕 杯子 钱包 热水".split()
PLACES = "教室 公司 医院 超市 家里 学校 公园 餐厅 办公室 仓库 书房 厨房 客厅 卧室 商场 花园 酒店 商店 路口".split()
BOXES = "书架 桌子 箱子 沙发 盒子 包裹 地板 窗户 餐桌".split()
PEOPLE = "小明 小红 小李 小王 老师 医生 同事 老板 小刚 小华 妈妈 姐姐 哥哥 爷爷 爸爸 学生 朋友 司机 经理 奶奶 老王 小强".split()


def natural_sample(rng, n, sample, moods, tokens, extended=False):
    def pick(group):
        return rng.sample([v for v in group if len(tokens(v)) == 1], 2)

    a, d = pick(ITEMS)
    b, e = pick(BOXES)
    c, f = pick(PLACES)
    kind = rng.choice(
        (
            "direct",
            "chain",
            "implicit",
            "implicit_chain",
            "affect",
            "affect",
            "negate",
            "missing",
            "carry",
        )
    )
    affect = kind == "affect"
    chain = kind in ("chain", "implicit_chain", "affect", "carry")
    implicit = kind in ("implicit", "implicit_chain") or (affect and rng.random() < 0.5)

    def put(x, y):
        template = rng.choice(
            (
                "把{}放到{}。",
                "{}被搬到了{}。",
                "{}收在{}。",
                "我的{}在{}。",
                "{}在{}里。",
                "{}装在{}里面。",
                "{}放在{}上。",
                "{}挪到了{}。",
                "我把{}放进{}。",
                "{}在{}。",
            )
        )
        return template.format(x, y)

    def mention(x):
        return rng.choice(
            ("先说说{}。", "刚才说的是{}。", "现在聊聊{}。", "刚才提到{}。", "现在我们说{}。")
        ).format(x)

    if affect:
        a, b, d, e = rng.sample(PEOPLE, 4)
        emotion, other = rng.sample(list(moods), 2)

        def pair(x, y):
            if extended and rng.random() < 0.7:
                return rng.choice(
                    ("{}与{}同组。", "{}跟{}同一队。", "{}搭配{}。", "{}和{}组队了。", "{}和{}在一组。")
                ).format(x, y)
            return rng.choice(
                ("{}和{}一组。", "{}的搭档是{}。", "{}的伙伴是{}。", "{}跟{}是队友。")
            ).format(x, y)

        facts = [
            ("a", pair(a, b)),
            ("b", b + rng.choice(("感到", "感觉", "很", "有点")) + emotion + "。"),
            ("d", pair(d, e)),
            ("e", e + "感觉" + other + "。"),
        ]
    else:
        facts = [("a", put(a, b)), ("b", put(b, c)), ("d", put(d, e)), ("e", put(e, f))]
    if kind == "missing":
        facts.pop(0)
    for _ in range(n - 2 - len(facts) - int(kind in ("carry", "negate"))):
        x, y = rng.sample([v for v in ITEMS + BOXES + PLACES if v not in (a, b, c, d, e, f)], 2)
        facts.append(("noise", put(x, y)))
    rng.shuffle(facts)
    if kind == "negate":
        facts.append(("negative", a + rng.choice(("没有放在", "并不在", "不在", "没放在")) + e + "。"))
    if kind == "carry":
        i = next(i for i, v in enumerate(facts) if v[0] == "b")
        facts[i] = ("old", put(b, f))
        if extended:
            forms = (
                "慢着，搬到{}去了。",
                "对了，又换去了{}。",
                "哦，最后改到{}。",
                "后来，换到{}那边了。",
                "我改主意了，放到{}。",
                "又换到{}了。",
            )
            facts.insert(i + 1, ("b", rng.choice(forms).format(c)))
        else:
            facts.insert(
                i + 1,
                (
                    "b",
                    rng.choice(
                        ("不对，改到{}了。", "后来挪到了{}。", "又换到{}了。", "现在搬到了{}。")
                    ).format(c),
                ),
            )
    start = max(0, len(facts) - rng.randrange(3))
    if kind == "carry":
        start = len(facts)
    facts.insert(start, ("focus", mention(a if implicit else d)))
    pos = 0 if kind == "carry" else rng.randint(0, start)
    facts.insert(pos, ("earlier", mention(d if implicit else a)))
    who = ("他" if affect else "它") if implicit else a
    if affect:
        query = rng.choice(
            (
                "{}的搭档需要什么回应？",
                "该怎么回应{}的队友？",
                "{}的伙伴需要哪种回应？",
                "{}的搭档需要哪种回应？",
            )
        ).format(who)
    elif chain:
        query = who + rng.choice(("最终在哪个房间？", "在哪个房间里？", "最后在哪儿？", "最后在哪里？"))
    else:
        query = rng.choice(
            ("{}直接放在哪里？", "我的{}在哪里？", "{}在哪？", "{}放哪里了？", "{}在哪个容器里？")
        ).format(who)
    if extended and affect and rng.random() < 0.65:
        query = rng.choice(
            (
                "该如何回应{}的搭档？",
                "怎么回应{}的伙伴比较好？",
                "现在要怎么回应{}的搭档？",
                "应该怎样回应{}的队友？",
            )
        ).format(who)
    target = "问" if kind == "missing" else moods[emotion] if affect else c if chain else b
    order = [tag for tag, _ in facts]
    return sample(
        [text for _, text in facts],
        query,
        target,
        n if kind == "missing" else order.index("a"),
        order.index("b") if chain else -100,
        order.index("focus"),
        (implicit, chain, affect),
        kind,
    )

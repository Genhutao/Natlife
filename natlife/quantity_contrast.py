"""Paired quantity lessons. Only this generator runs during contrast training.

Given the same surroundings, timing, numbers and question, changing the
motion must change the operation. A separate set of pairs changes whether
the first phrase denotes a holder or a place. No evaluation inputs are read.
"""

from .quantity_digits import spell
from .quantity_lessons import (
    CHARS,
    ENDINGS,
    INVENTORY,
    MINUS,
    PLUS,
    choose,
    construct,
    sample,
)
from .quantity_rehearse import rehearse

A, B, U, I, O, T = [(k,) for k in ("a", "b", "unit", "item", "owner", "other")]

# Predicates here belong to the data generator. They are never used at inference.
MOVEMENTS = (
    (
        "只",
        "椋鸟|蜻蜓|信鸽|喜鹊|大雁",
        "飞来|飞进来|飞回|飞到这里",
        "飞走|飞远|飞掉|飞出去",
    ),
    ("只", "藏獒|小鹿|雪貂|花猫", "跑来|跑进来|跑回|跑过来", "跑走|跑远|跑掉|跑出去"),
    ("条", "鲈鱼|白鲢|银鱼|海豚", "游来|游回|游进来|游到这里", "游走|游远|游出去|游离"),
    (
        "辆",
        "面包车|板车|小轿车",
        "驶来|开到这儿|开回来|开进来",
        "驶离|开走|驶出去|开出去了",
    ),
    ("艘", "渔船|邮轮|帆船", "靠岸|驶进来|返回|停靠", "离港|开走|驶出|驶离"),
    ("名", "选手|店员|会员|歌手", "报到|进来|加入|归队", "离开|退出|离队|走掉"),
    ("位", "顾问|教师|观众", "走来|赶来|走进来|赶到", "走开|走远|走出去|离去"),
    ("匹", "赛马|小马|骏马", "奔来|跑回来|跑进来", "跑开|跑丢|跑出去了"),
    ("架", "模型机|直升机|客机", "降落|飞到|飞回|返回", "起飞|飞离|离开|飞走"),
)


def _word(r, width):
    # Draw new character combinations, including rarely encountered embeddings.
    return "".join(
        r.choice(CHARS) if r.random() < 0.20 else chr(r.randrange(0x4E00, 0x9FA6))
        for _ in range(width)
    )


def _site(r):
    stem = (
        _word(r, r.randint(1, 4))
        if r.random() < 0.56
        else choose(
            r,
            "井口|梯子|院子|石滩|溪流|大门|石桥|箱子|路口|停车场|农庄|果园|池子|营地|教堂",
        )
    )
    return stem + choose(
        r, "里|内|上|旁|旁边|边|边上|边|外|附近|前|前面|后面|下|那头|周围|中间|畔"
    )


def _name(r):
    first = choose(
        r,
        "王李张刘陈杨黄赵吴周|徐孙马朱胡郭何林高罗|郑梁谢宋唐许韩冯邓曹|彭曾肖田董潘袁蔡蒋余|于杜叶程魏苏吕丁任沈|姚卢姜崔钟谭陆汪范金|石廖贾夏韦付方白邹孟|熊秦邱江尹薛闫段雷侯|龙史陶黎贺顾毛郝龚邵|万钱严赖覃洪武莫孔向",
    )
    if r.random() < 0.35:
        return r.choice(first) + _word(r, r.choice([1, 2]))
    return _word(r, r.choice([1, 2, 2, 2, 3, 3, 4]))


def pair(r):
    """Produce two compatible turns sharing entities, or a controlled contrast."""

    def pick(s):
        return choose(r, s)

    def number(x):
        return spell(x) if r.random() < 0.23 else str(x)

    owner, other = _name(r), _name(r)
    if owner == other:
        return pair(r)
    location = _site(r)
    x = r.randint(4, r.choice([19, 64, 160, 472]))
    unit, *items = r.choice(INVENTORY).split()
    item = _word(r, r.randint(1, 5)) if r.random() < 0.66 else r.choice(items)
    v = {
        "a": number(x),
        "b": number(r.randint(1, x)),
        "owner": owner,
        "other": other,
        "unit": unit,
        "item": item,
    }
    lead = pick("换件事，|另外一件事。|再问道题，|顺便算算，|先算个数。||||||||")
    status = pick(
        "有|有|起先有|原有|先有|原先有|最早有|本来有|当时有|一度有|目前有|共有"
    )
    sep = pick("，|，|，|。|；|,| ")
    time = pick(
        "随后|之后|又|没多久|不久后|隔了一阵|这时|刚才|接着|一转眼|后来|接下来||"
    )
    stop = pick("。|。|！|")
    form = pick("digits|digits|digits|digits|normal|normal|equation|chinese")
    suffix = "" if form == "normal" else pick(ENDINGS[form]) + stop

    def question():
        return (
            pick("眼下|这会儿|那|算一算，|数数看，|现在|到最后|那么||")
            + pick(
                "有几|合计几|共有多少|剩几|一共有几|总共几|还能数到多少|一共多少|能看到几|还有多少"
            )
            + v["unit"]
            + pick("呢？|？|？|?|。")
            + suffix
        )

    def row(parts, op, fmt=form, mode="event"):
        return construct(parts, v, op, mode, fmt)

    p = r.random()
    if p < 0.34:
        unit, names, gain, loss = r.choice(MOVEMENTS)
        v.update(unit=unit, item=pick(names) if r.random() < 0.79 else item)
        first = [
            lead,
            r.choice([location, location, location, "", O]),
            status,
            A,
            U,
            I,
            sep,
        ]
        # Neutral and potentially misleading adverbs occur with BOTH directions.
        second = [
            time,
            pick("有|又有|正好有|看见|竟有|又|||"),
            B,
            unit,
            pick("|||" + v["item"]),
        ]
        second += [pick("一起|刚|又|突然|先后|都|||")]
        tail = [pick("了，|，|。|了。"), question()]
        if r.random() < 0.22:
            # One amount refers to a previous observation in L1.
            first = [lead]
            second[2:4] = [A, U]
            second[4] = r.choice([I, "", ""])
        return tuple(
            row([*first, *second, pick(verbs), *tail], op)
            for op, verbs in (("plus", gain), ("minus", loss))
        )
    if p < 0.52:
        # Minimal pair isolates the owner slot. Names stay names for both
        # directions. Spatial phrases must leave *both* owner pointers null.
        op = pick("plus|minus")
        verb = pick(
            "收进|添入|运来|搬进|补进|又买了|添置|存入|放进|买下|领到"
            if op == "plus"
            else "售出|搬走|卖出|取走|扣掉|捐出|借出|寄出|送走|送出|交出"
        )
        verb += pick("||了") if not verb.endswith("了") else ""
        status = (
            pick("先收下了|拿到|买了|收到了|有|最早得到|先领取了|准备了")
            if r.random() < 0.35
            else status
        )
        tail = [status, A, U, I, sep, time, verb, B, unit, sep, question()]
        return tuple(row([lead, subject, *tail], op) for subject in (O, location))
    if p < 0.65:
        if r.random() < 0.65:
            unit, names, *_ = r.choice(MOVEMENTS)
            v.update(unit=unit, item=pick(names) if r.random() < 0.6 else item)
        return tuple(
            row([lead, subject, status, A, U, I, stop], "set", "store")
            for subject in (O, location)
        )
    if p < 0.74:
        return tuple(
            row(
                [
                    pick("过后|忽然|接下来|这时|再|于是|刚刚|后来|又|||"),
                    pick(verbs),
                    A,
                    U,
                    stop,
                ],
                op,
                "store",
            )
            for op, verbs in (
                ("plus", PLUS + "|加进了|存入了|添了|补了|添上了|增加了|领了|买进了"),
                ("minus", MINUS + "|取出了|拿去了|扣了|丢了|用掉了|卖掉了|卖出了"),
            )
        )
    if p < 0.83:
        start = [
            lead,
            O,
            pick("有|手里有|购入了|拿到了|买了|收到|收到了|存着|收下了|新收了"),
            A,
            U,
            I,
        ]
        verb = pick(
            "交出|卖出|分掉|寄走|送掉|丢失|丢掉|取出|送出|借出|加进|新买|收到|买入"
        )
        tail = [
            *start,
            sep,
            time,
            verb,
            pick("了一点|了几个|一批|若干|了一些|一些|一部分|了好些"),
            sep,
            question(),
        ]
        return row([*start, stop], "set", "store"), row(tail, "unknown")
    if p < 0.90:
        # The receiver is always the grammatical subject of "receive".
        # Swap *values*, never the owner/other pointer labels.
        reverse = {**v, "owner": other, "other": owner}
        return (
            row(
                [
                    lead,
                    O,
                    pick("转交给|交给|送给|发给|还给|给了|让给|递交给|转给"),
                    T,
                    A,
                    U,
                    I,
                    stop,
                ],
                "send",
                "store",
            ),
            construct(
                [
                    lead,
                    O,
                    pick("从|向|刚从"),
                    T,
                    pick("那儿拿了|手里借了|那里取了|拿到|手里收到|那里领了"),
                    A,
                    U,
                    I,
                    stop,
                ],
                reverse,
                "receive",
                "event",
                "store",
            ),
        )
    if p < 0.95:
        ask_form = "digits" if form == "equation" else form
        end = "请报数字。" if form == "equation" else suffix
        return (
            row([lead, O, status, A, U, I, stop], "set", "store"),
            row(
                [
                    O,
                    pick("手上有几|如今还有几|总共多少|还存着多少|现在共有几"),
                    U,
                    I,
                    "？",
                    end,
                ],
                "ask",
                ask_form,
            ),
        )
    body = [O, status, A, U, I, sep, time, pick("加了|买了|分走了|拿走了"), B, unit]
    return (
        row(
            [pick("复述“|抄下“|把这句翻成德文：“|原样念“"), *body, "”。"],
            "none",
            "normal",
        ),
        row(
            [
                pick("你说“|刚才她说“|大家都说“"),
                *body,
                pick("”，你信吗？|”，消息是谁传的？|”，我可没这么讲。"),
            ],
            "none",
            "normal",
        ),
    )


def batch(r, size):
    """Keep prior lessons interleaved, without splitting contrastive pairs."""
    rows = []
    for _ in range(size // 2):
        if r.random() < 0.44:
            rows.extend(pair(r))
        else:
            rows.extend((rehearse(r), rehearse(r) if r.random() < 0.70 else sample(r)))
    if size % 2:
        rows.append(rehearse(r))
    return rows

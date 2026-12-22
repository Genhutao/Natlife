"""Additional unknown names, postposed verbs and changes of plan. Training only."""

from .quantity_anchored import task
from .quantity_digits import spell
from .quantity_lessons import CHARS, INVENTORY, choose, construct, sample


def rehearse(r):
    def pick(s):
        return choose(r, s)

    p = r.random()
    if p < 0.45:
        return task(r)
    if p < 0.61:
        return sample(r)
    letters = (
        CHARS
        + "禾货抽朱草河亭秋皖蓉何荷亭樱盐按珍洋薄音青庚糖盒抽菊里岸柿鹿丸清筒套三米邮群章求年君晨程钱云"
    )

    def thing():
        return "".join(r.choices(letters, k=r.randint(1, 4)))

    def number(n):
        return spell(n) if r.random() < 0.28 else str(n)

    a = r.randint(2, 130)
    unit, *names = r.choice(INVENTORY).split()
    item = thing() if r.random() < 0.68 else r.choice(names)
    owner = thing()
    values = dict(a=number(a), b=number(r.randint(1, a)), unit=unit, owner=owner, item=item)
    A, B, U, I, O = [(k,) for k in ("a", "b", "unit", "item", "owner")]
    q = pick(
        "。用数字作答|只要数字|，报个数|只写答案里的数字|。只报数字|用阿拉伯数字说|。仅写数字|只回一个数|请写数字"
    )
    tail = pick("。|？|。||")
    if p < 0.75:
        if r.random() < 0.72:
            return construct(
                [O, pick("有|有|有|拿到|收藏了|已经有|现在有|留有"), A, U, I, tail],
                values,
                "set",
                "event",
                "store",
            )
        return construct(
            [O, pick("有几|手里还有多少|现有多少|余下几|现在剩下几"), U, I, "？", q, tail],
            values,
            "ask",
            "event",
            "digits",
        )
    if p < 0.80:
        return construct(
            [
                pick(
                    "回头聊最初的事吧，|好吧，还是原来的计划。|接着上面的话说，|想到之前那个提议，|回到头一个话题来。|"
                ),
                pick(
                    "原先的难点是啥|我那会儿有什么麻烦事|我究竟是哪里不太方便|具体又有什么限制呢|咱们要解决的困难是什么|我有啥为难的地方|是什么条件限制了我|我当时不方便做什么|你记得我遇到什么困难吗|我讲的困难是什么|难办的地方在哪儿"
                ),
                tail,
            ],
            {},
            "recall",
            "event",
            "normal",
        )
    unit = pick("只|只|只|只|个|位|头|名|辆|台|盏")
    values["unit"] = unit
    values["item"] = r.choice(
        {
            "只": [
                "海鸥",
                "飞虫",
                "和平鸽",
                "家雀",
                "麻鸭",
                "狐狸",
                "袋鼠",
                "猎犬",
                "白兔",
                "黑猫",
                "鹧鸪",
            ],
            "个": ["人", "旅客", "男孩"],
            "头": ["牛", "羚羊"],
            "辆": ["卡车"],
            "台": ["车"],
            "位": ["顾客"],
            "盏": ["灯"],
            "名": ["学生", "同学"],
        }[unit]
    )
    action = r.choice(("minus", "plus"))
    verb = pick(
        "跑走|跑了|飞离|跑远|飞走|走掉|离开|下车|溜掉|跑出去|飞出去|离队|走失|散去|出去了|跑丢|游走|不见"
        if action == "minus"
        else "赶到|赶来|进来|过来了|跑来|飞来了|加入|来到这边|走过来|回来了|走进来|上车|归队|回来"
    )
    d = r.random() < 0.65
    return construct(
        [
            pick("当时|最早|之前|场上|刚刚|那里|我这边|开头|早先|草场上|公园里|树下|院外|屋内|门边|"),
            pick("原本有|一共有|原有|有|一度有|能看到|起初有|共|"),
            A,
            U,
            I,
            pick("。|，|；"),
            pick(
                "然后|一下子|随后|现在|片刻后|当中|有|其中有|刚才|那里面"
                if action == "minus"
                else "后来又有|又有|然后有|不一会儿有|然后又有|当时有|接下来又有|这时候"
            ),
            B,
            unit,
            pick("都|一起|先|已经|又|||"),
            verb,
            pick("了，|，|。|了。"),
            pick(
                "后来还有几|眼下有多少|还剩多少|加起来有几|此刻剩余多少|还留了几|现在有几|现有几|一共有几"
            ),
            unit,
            "？",
            q if d else "",
            tail,
        ],
        values,
        action,
        "event",
        "digits" if d else "normal",
    )

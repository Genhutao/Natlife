"""Independent, synthetic language supervision for episodic versus recurring events.

Training sees neither outcome values from evaluation worlds nor any memory
provenance. Surface variants reuse the same operands across positive and
negative examples. For contrastive negation, the final addressed clause wins.
"""

from .occasion_lessons import BANK, RECALL, SKY, TAG, clock, draw, pick
from .occasion_verify_lessons import sample as check_example
from .trace_context_reader import ACTS, DAYS, FIELDS, TARGETS


def frame(tagged, mode="defer", target="none", day=-1, period=0, weather=0):
    pieces, labels = [], []
    mask = 0
    start = 0
    for found in TAG.finditer(tagged):
        text = tagged[start : found.start()]
        pieces.extend((text, found[2]))
        label = FIELDS.index(found[1]) + 1 if mode != "defer" else 0
        labels.extend([0] * len(text) + [label] * len(found[2]))
        if label:
            mask |= 1 << (label - 1)
        start = found.end()
    pieces.append(tagged[start:])
    labels.extend([0] * len(tagged[start:]))
    classes = ACTS.index(mode), TARGETS.index(target), DAYS.index(day), period, weather, mask
    return "".join(pieces), classes, labels


def named(r, field):
    if field == "food" or r.random() < 0.58:
        return draw(r, field)
    # Unusual combinations prevent memorization of a short list of slots.
    chars = "眠云天露清秋白风河芍馨蓝菁柳糖茶荔月石桑梁山兰锡冬素兰舟楚泉温沈雪莹离珊平安东苑锦廷今夏果岸林果林里竹明印北谣同雅小许宁王徐于周城昕影良思青青春雨青平紫杨飞沐峰和韩叶罗"
    entity = "".join(r.choices(chars, k=r.choice((2, 2, 2, 3))))
    if field == "place":
        entity += pick(
            r,
            "园|桥|路|街|铺|门|楼|岛|市|摊|公园|镇|里|馆|苑|巷|城|小吃店|大厦|村|口|台|坊|亭|餐厅|饭店|食堂|街道",
        )
    return f"<{field}>{entity}</>"


def sample(r):
    def p(raw):
        return pick(r, raw)

    choice = r.random()
    if choice < 0.13:
        text, labels, _ = check_example(r)
        # Reserve unrelated utterances, attribution, verification and
        # denials for their respective existing readers.
        if labels[0] != 2:
            return frame(text)
    who, where, food = (named(r, k) for k in FIELDS)
    target = r.choices(("food", "person", "place"), (0.70, 0.15, 0.15))[0]
    habitual = r.random() < 0.52
    mode = "habit" if habitual else "query"
    when = r.choice((-1, -1, 0, 0, 1, 1, 1, 2, 3, r.randint(1, 31), r.randint(1, 31)))
    day = -1 if habitual else when
    period = 0 if r.random() < 0.72 else r.randint(1, 5)
    weather = 0 if r.random() < 0.73 else r.randint(1, 8)
    time = clock(r, day, period)
    sky = r.choice(SKY[weather]) if weather else ""
    person = p("同|跟|跟|跟|跟|和|和|和|和|与|陪|约了") + who + p("|||||||一起|一块|一块儿|一道")
    place = p("在|在|在|到|去|去了|跑去|到过") + where
    dish = p("吃|点|吃了|点了|吃的|吃过|尝了|吃着|吃一份|点了份") + food
    if target == "food":
        if r.random() < 0.76:
            place = ""
        if r.random() < 0.29:
            place, person = (place or "在" + where), ""
        dish = ""
    elif target == "place":
        place = ""
        if r.random() < 0.4:
            dish = "吃饭"
    elif target == "person":
        person = ""
        if r.random() < 0.4:
            dish = "吃饭"
    connectors = (
        "",
        "，",
        "那次，",
        "的那回，",
        "那一顿，",
        "那天",
        "那会儿，",
        "那一回",
        "时，",
        "吃饭那次，",
        "吃饭的时候，",
        "吃东西那回，",
        "那顿饭，",
        "那顿，",
        "吃饭，",
    )
    if target == "food":
        connectors += ("", "", "", "一块吃饭的时候，", "出去吃饭时，")
    connector = r.choice(connectors)
    if habitual:
        connector = p(
            "||||||，|一起的时候，|一块吃饭的时候，|一块儿的时候，|吃饭的时候，|一起吃饭时，|吃饭，|吃饭时|在一起时|的时候，|吃东西时，|时，"
        )
    ask = p(
        {
            "food": "吃的是什么|吃的什么|吃的啥|吃啥|吃什么|吃些什么|吃了啥|吃了什么|都吃了什么|都吃什么|会吃什么|都吃啥|吃的是哪样|吃的什么东西|吃的是哪道菜|吃的是啥|点的啥|吃什么东西|吃点什么|点些啥|点的什么|点了什么|点的是什么|吃了什么菜|吃啥东西|选的什么吃的|点的哪道菜|吃了些什么|吃的是啥来着",
            "person": "跟谁|和谁一起|跟谁吃的|和谁在一起|跟谁一块吃|和谁一块|跟谁一块儿|身边有谁|同行的是谁|跟哪个人|和谁同去|同伴是哪位|陪我吃饭的是谁",
            "place": "在哪儿吃|在哪吃的|在哪里|去了哪里|在什么地方|哪儿吃的|去的哪家店|去的哪里|在哪里吃的|去哪里吃|跑到哪儿去了|在哪儿吃饭|去什么地方吃",
        }[target]
    )
    frequency = p(
        "平时|往往|平常|平日|平日里|平素|经常|每回|每次|一直|总是|通常|一般|时常|常常|习惯|多半|经常会|老是|大多数时候|一般来说|通常会|多数时候|大多|常|一向|老|习惯性地"
    )
    front = p("|||我|我|我|我|我本人")
    second = p("|||我|我")
    arrangement = r.randrange(4)
    if not habitual and day == -1 and not (time or sky):
        time = p("||刚才|那次|那一顿|之前|上次|那天|那一回|先前|刚刚|前一回|上回|刚说的")
    if habitual:
        if arrangement == 0:
            front = frequency + front
        elif arrangement == 1:
            front = (front or "我") + frequency
        elif arrangement == 2:
            second += frequency
        else:
            ask = frequency + ask
    if sky:
        intro = sky + p("那会儿|的时候|那回|时|那天|那次|的那天") + p("|||，")
        if r.random() < 0.5:
            front = intro + front
        else:
            connector = p("碰上|赶上|正好|遇到|刚好|，外面") + intro
    body = r.choice((person + place, person + place, place + person)) + dish
    begin = r.choice((time + front, front + time))
    question = begin + body + connector + second + ask
    if habitual and r.random() < 0.14:
        # Minimal contrast between a one-off and an established tendency.
        question = (
            p(
                "单独那次不算，|我没问今天，|别只看那一天，|不是想问上一次，|抛开昨天那顿，|我问的是习惯，"
            )
            + question
        )
    elif not habitual and r.random() < 0.14:
        question = (
            p(
                "不问平时，|我不想知道经常吃啥，|别管习惯，|没问你平常，|先不说平日，|不是说一般情况，"
            )
            + question
        )
    prefix = p(RECALL)
    end = p(
        "||？|?|？|呀？|啊|呢|呀|呢？|是什么来着|来着？|来着|啊？|了么|呀！|呢，记得吗|你还记得吗？"
    )
    if choice < 0.39:
        spoken = p("你|她|他|小余|我上司|这只猫|我朋友|我同学|他们|你妹妹|发小")
        verb = p("学做|做了|煮了|端了|盛了|买了|炖了|订了|卖了|尝试做|用掉了|泡了|偷了")
        event = (
            p("我跟|我平时和|我经常跟|昨天我跟|那次我和|我陪")
            + who
            + place
            + p("吃了|吃|点的是|常吃|吃的是|点了")
            + food
        )
        distractor = r.choice(
            (
                p(
                    "请翻译|重复一遍|帮我改写|怎么理解|能不能换种说法|她刚才说|例句|他说的是|这段是小说里的对白"
                )
                + "“"
                + question
                + "”",
                p("假如|要是|万一|如果|假定|比如说|以后|下次|明天|过两天|我准备|明早|下个星期|等下")
                + question,
                spoken + p("常常|平时|经常|那次|昨天|早上") + body + ask,
                event,
                event + p("对不对|是不是|对吧|有这事吗|吗|没记错吧|对吗"),
                p("我没|我又没|我从来不|我根本没|我也没说过|我不想|我没有说|我可没")
                + body
                + p("吃过饭|出去吃东西|一起吃过东西"),
                front + time + place + p("我跟谁|和谁一起|谁帮我|跟哪个同学") + verb + food,
                p("我|我平时|那天我|我以前")
                + person
                + place
                + p(
                    "做了什么|看了什么|吃那个了吗|去了几次|买的什么|关系好吗|怎么了|喜欢吃辣吗|该不该去|想吃什么|想点什么|什么时候去的|几点才吃东西|应该吃什么|该点什么|推荐吃啥|做点什么|做什么好|当时怎么想的|在做什么|他吃的什么"
                ),
                p("跟我说|先说说|我想听")
                + r.choice(BANK["activity"])
                + p("是什么意思|好玩吗|的做法|这个词怎么读|的经历|吗"),
            )
        )
        return frame(prefix + distractor + end)
    return frame(prefix + question + end, mode, target, day, period, weather)

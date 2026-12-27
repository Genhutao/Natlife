"""Joint current-turn supervision with explicit lexical holdout at training.

No evaluation names, causes of failure, original dialogues, witnesses or
test-derived text enter this generator. Outputs are always current frame labels.
"""

from .occasion_lessons import BANK, SKY, TAG, clock, draw, pick
from .occasion_model import WORDS
from .trace_context_lessons import named
from .trace_context_lessons import sample as question
from .trace_context_shared import DAYS


def labels(text, action=0, target=0, day=-1, period=0, weather=0):
    result = []
    mask = [0] * len(WORDS)
    tags = []
    pos = 0
    for span in TAG.finditer(text):
        outside = text[pos : span.start()]
        k = WORDS.index(span[1]) + 1 if action else 0
        result.extend((outside, span[2]))
        tags.extend([0] * len(outside) + [k] * len(span[2]))
        if k:
            if mask[k - 1]:
                raise ValueError("duplicate entity in supervised observation")
            mask[k - 1] = 1
        pos = span.end()
    result.append(text[pos:])
    tags.extend([0] * (len(text) - pos))
    return "".join(result), (action, target, DAYS.index(day), period, weather, *mask), tags


def sample(r):
    def p(raw):
        return pick(r, raw)

    if r.random() < 0.29:
        text, frame, tags = question(r)
        kind, target, day, slot, air, mask = frame
        return (
            text,
            (kind, target, day, slot, air, *((mask >> k) & 1 for k in range(len(WORDS)))),
            tags,
        )
    who = named(r, "person")
    where = named(r, "place")
    what = draw(r, "activity")
    emotion = draw(r, "feeling")
    day = r.choice((-1, -1, -1, -1, -1, -1, 0, 0, 1, 1, 2, 2, 3, r.randrange(4, 32)))
    slot = r.choice((0, 0, 1, 1, 2, 2, 2, 3, 4, 4, 4, 5))
    air = r.randint(1, 8) if r.random() < 0.78 else 0
    when = clock(r, day, slot)
    weather = r.choice(SKY[air]) if air else ""
    if r.random() < 0.47:
        food = draw(r, "food")
    else:
        # Random syllable clusters exercise boundaries independently of a fixed lexicon.
        chars = "春飘双色茶香糯软芝麻黄栗润玉花丝甜煎霜榆棉蔬素盐灰豆青云海江山糖梅竹蒸野菌龙须梗菠菜薄荷茉莉米油香干鲜豆肉汤乳雪嫩姜"
        dish = r.choice(BANK["food"])
        added = "".join(r.choices(chars, k=r.randint(1, 4)))
        compound = r.choice(
            (
                added + dish,
                dish + added,
                added
                + p("盅|煲|糕|派|饭|丸|卷|羹|糍|粥|汤|面|粉|包|酥|米线|酸奶|砖|馅饼|煎蛋|三明治"),
            )
        )
        food = f"<food>{compound}</>"
    prefix = p(
        "||||||对了，|聊件事，|跟你说，|想起来了，|唉，|我记得|对对对，|我印象里|忽然记起|还没跟你说，|你猜怎么着，|顺带说下，|记一下，"
    )
    agent = p("我|我|我|我|我|我本人||")
    opening = r.choice((agent + when, when + agent))
    company = p("跟|和|和|同|跟|陪|约了|约上|叫上") + who + p("|||||一起|一块儿|一同")
    place = p("在|在|在|在|去了|到了|到|跑去|去|来到了") + where
    dish = (
        p(
            "吃了|吃的|吃的是|吃的是|点了|点的是|点过|尝了|尝的|品尝了|吃了一份|点了一份|吃了份|点了份|点的那道是|挑了|吃了碗|要了|吃的那道菜是|吃着|吃了一个|喝的是|喝了|选了|吃了个|吃过"
        )
        + food
    )
    kind = r.random()
    if kind < 0.68:
        body = r.choice(
            (
                company + place + dish,
                place + company + dish,
                company + place + dish,
                place
                + dish
                + "，"
                + p("是跟|当时跟|和|那会儿同")
                + who
                + p("一起的|一块儿|一起去的|一起|碰面"),
                company + place + p("，|吃饭，|吃了顿饭，|坐下后，|吃东西，|见面后") + dish,
                company + dish + p("，地点在|，去的是|，当时在|，在") + where,
            )
        )
    elif kind < 0.77:
        body = r.choice((place + dish, company + dish, dish))
    elif kind < 0.90:
        body = (
            r.choice((place + company, company + place, company, place))
            + p("去|在忙着|一起|一起去|一块儿|专门去|去参加|")
            + what
        )
    else:
        body = company + place + what + p("，还|，然后|，之后|，顺便") + dish
    aside = ""
    if r.random() < 0.25:
        aside = (
            p(
                "，那时感觉有点|，我当时挺|，心里特别|，感觉挺|，心情有点|，觉得很|，我还蛮|，当时心情很"
            )
            + emotion
            + p("|||的|啊")
        )
    if air:
        if r.random() < 0.28:
            opening = r.choice((opening + weather + "，", weather + "，" + opening))
        else:
            body += (
                p(
                    "，|，那会儿|。当时|，当时|，当时|，天气|，那天|，外面|，外头|，外头正|，那时候|；刚好|，外边|，当时外面|，出门碰上|，那阵|，刚好|，后来|。外面|，路上"
                )
                + weather
            )
    end = p("|||。|。|。|。|！|啊|呀|呢|来着|来着。|嘛")
    message = prefix + opening + body + aside + end
    if r.random() < 0.64:
        return labels(message, 3, 0, day, slot, air)
    negative = r.choice(
        (
            p(
                "我没说过|别误会成|我朋友跟我说|听他说|我同学说|假设当时|如果|要是|万一|原文里说|小说主人公说|据说|老师让我们念|我看到一句话|写一段话，内容是|请照念|请转成英文|请分析|请把这句扩写为一段话|举个例子|比方说|待会儿|下周|以后想试试|明天想去|我做梦梦见|你觉得"
            )
            + message,
            message
            + p(
                "你能重复一下这句话吗|翻译一下。|只是个假设|这话自然吗|帮我修改下|这句主语是什么|我这样说过吗|刚才只是念台词|这句话怎么理解|这样讲会不会有点奇怪|帮我改成第三人称|请标出动词。|写成疑问句|这段是转述别人的。|其实我没去，只是假装的。"
            ),
            p(
                "不对，|说反了，|刚才写错了，|纠正下，|我说错了，|上面写的不对，|我改一下，|我记岔了，"
            )
            + message,
            opening
            + body
            + aside
            + p(
                "吗？|，没记错吧|对不对|对吧？|是真的吗|，是不是|，是吗|吗|了没|是不是这样|，我真有说过吗|，对吗？|，我怎么不记得|还是别的时候？"
            ),
            p("我妹妹|他|她|同事|我爸|朋友|我妈|你|邻居|我哥哥|你同学|我表姐")
            + when
            + body
            + aside
            + end,
            opening
            + p(
                "才没|不想|没|根本没|以后想|打算|不记得有没有|没打算|准备|不想再|想过要|约好下次要|很想|不愿意|错过了|差一点就"
            )
            + body
            + end,
            p(
                "我吃的是|你上次说我吃的是|我刚才说过我吃的是|我喝的不是|那顿是不是|点的是|我去的是|跟我去的是|地点是|我刚才说的不是|前面那句写的是"
            )
            + r.choice((food, who, where))
            + p("。|吧|？|对吗|是吗|吗|，我没记错吧|，你确定吗|对不对"),
        )
    )
    return labels(negative)

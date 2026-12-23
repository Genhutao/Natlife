"""Synthetic grounding episodes with shared and competing addresses.

Training annotations refer to generated slots. The deployed encoder has
no access to these tables. Single-event and double-event facts are mixed
with self-reports, questions, quotations, missing details and plans.
"""

from random import Random

from .native_binding import FIELDS
from .native_encounter import CAST, FEELING, HOBBY, MEAL, OBJECT, PLACE, pair
from .timeline import symbols

CLOCK = (
    "昨天中午",
    "上周一早上",
    "前天晚上",
    "昨天早上",
    "今天中午",
    "昨天晚上",
    "今天早上",
    "前天早上",
    "上周五下午",
    "昨日傍晚",
    "昨天夜里",
    "周二晚上",
)
VOCAB = {id(k): tuple(k[0].split()) for k in (CAST, OBJECT, PLACE, HOBBY, MEAL)}


def synthetic(r: Random):
    def pick(s):
        return r.choice(s.split("|"))

    def word(pool):
        if r.random() < 0.58:
            return r.choice(VOCAB[id(pool)])
        return "".join(chr(r.randrange(0x4E00, 0x9F00)) for _ in range(r.choice((2, 2, 2, 3, 3, 4))))

    def two(pool):
        a, b = word(pool), word(pool)
        while a in b or b in a:
            b = word(pool)
        return a, b

    a, b = two(CAST)
    x, y = two(OBJECT)
    l, m = two(PLACE)
    j, k = two(HOBBY)
    p, q = two(MEAL)
    t, u = r.sample(CLOCK, 2)
    f, g = r.sample(FEELING, 2)
    kind = r.choice(FIELDS[1:])
    tail = pick("。|！||啊|呢|。|。|！|")
    pre = pick(
        "|||记得，|其实|好吧，|听我说，|别忘了，|顺便说一句，|对了，|还有，|刚才|是这样，|我记得，|刚刚|情况是这样的，"
    )
    ask = pick(
        "||那|告诉我|想问一下，|能不能说说|你记得|我想知道，|只说结果，|还记不记得，|快帮我想想，"
    )
    stop = pick("？|呢|呢？|呀|啊|来着|来着？|？||？")

    def fact(key, value, extra=""):
        return (kind, key, extra, value)

    def tie(s, question, primary, second=None):
        return (pre + pick(s) + tail, tuple(h for h in (primary, second) if h)), (
            ask + pick(question) + stop,
            (primary[:3] + ("",),),
        )

    if r.randrange(7) == 0:
        z = pick(
            f"我真的很想你|我没吃东西|{x}去哪儿了我也不知道|我没有说{a}在{l}|不清楚{a}的名字|我们什么时候聊过这个|{a}的生日是哪天|请重复刚才的话|你喜欢做什么|你到底是谁|你愿意当我的朋友吗|你能跟我说晚安吗|我肚子饿了|这故事要怎么写|谢谢你能陪我|把‘我喜欢{j}’翻译一下|如果{x}在{l}呢|先不告诉你{t}吃的什么|开个玩笑|先别说话|请描述一下当时的情况|{a}的兴趣你清楚吗|谁让你说这句话|我在考虑要不要吃{p}|{a}还没去{l}|谁给我打电话了|我和你一起怎么样|{l}有多远|为什么有人喜欢{j}|想聊一会儿|我对{j}没兴趣|你为什么喜欢我|能不能解释上一句|换个话题|{x}是什么颜色|我想试试{j}"
        )
        return ((pre + z + tail, ()), (ask + z + stop, ()))
    if kind == "where":
        qu = f"在哪里能找到{x}|我的{x}放哪儿了|拿{x}得去哪里|去什么地方取{x}|上哪拿{x}|找{x}要去哪里|能说一下{x}的位置吗|{x}现在放在哪里了|{x}到底在什么地方|{x}具体在哪儿|应该去哪取走{x}|{x}搁哪儿|{x}最后在什么地方"
        if r.randrange(2):
            return tie(
                f"{x}在{l}，{y}在{m}|{x}留在{l}了，{y}收在{m}|我把{x}搁在{l}，还把{y}放在{m}|{x}我放{l}了；至于{y}，放{m}了|{x}送到了{l}。{y}送到了{m}",
                qu,
                fact(x, l),
                fact(y, m),
            )
        return tie(
            f"{x}放在{l}|我把{x}留在{l}了|{l}那儿放着{x}|去{l}就能找着{x}|我把{x}放到{l}了|{x}本来搁在{m}，后来搬到{l}|有人以为{x}在{m}，实际在{l}|原以为{x}在{m}，查过才发现是在{l}|不是{m}，{x}一直放在{l}呢|我在{l}看见了{x}，并不在{m}|放{x}的地方是{l}",
            qu,
            fact(x, l),
        )
    if kind == "meal":
        qu = f"{t}吃的啥|我{t}吃什么了|{t}那餐吃的是什么|{t}的饭是什么|{t}我吃了什么东西|我{t}吃的是啥|回忆一下{t}吃过的东西|{t}我吃的什么来着"
        if r.randrange(2):
            return tie(
                f"{t}我吃{p}，{u}我吃{q}|{t}吃了{p}，{u}吃的是{q}|我{t}吃的{p}，{u}吃了{q}|{t}那餐是{p}；{u}那餐是{q}",
                qu,
                fact(t, p),
                fact(u, q),
            )
        return tie(
            f"我{t}吃掉了{p}|{t}吃了份{p}|{t}和{a}吃的是{p}|{t}那顿我点的是{p}|{t}吃的是{p}|我{t}就吃了{p}|{t}，我跟{b}去吃{p}",
            qu,
            fact(t, p),
        )
    if kind == "emotion":
        qu = f"{a}是什么心情|{a}现在心里怎么样|说一下{a}的感受|{a}是什么感觉|{a}的情绪呢|{a}心情如何|{a}当时什么感受|{a}心里是什么滋味"
        if r.randrange(2):
            return tie(
                f"{a}感觉很{f}，{b}很{g}|{a}说自己{f}，{b}说自己{g}|{a}觉得{f}，{b}却很{g}",
                qu,
                fact(a, f),
                fact(b, g),
            )
        return tie(
            f"虽然我{g}，但{a}心里很{f}|听{a}说他很{f}，我却有点{g}|{a}觉得{f}|{a}说她有些{f}|我{g}，{a}却说自己{f}",
            qu,
            fact(a, f),
        )
    if kind == "parcel":
        qu = f"{x}送给谁了|{x}现在谁拿着|谁接过了{x}|在谁手上能拿到{x}|{x}交到了谁手里|{x}最后归谁|谁帮忙保管{x}"
        return tie(
            f"{b}将{x}交给了{a}|帮{b}保管{x}的是{a}|{b}的{x}现在由{a}拿着|{a}拿了{b}的{x}|{x}被{b}转交给了{a}|{b}把{x}递到了{a}手上|{x}是{a}从{b}那里拿的",
            qu,
            fact(x, a),
        )
    if kind == "heard":
        qu = f"{x}在{l}这话谁说的|{x}在{l}是谁告诉我的|说{x}放在{l}的人是谁|谁提到{x}在{l}|关于{x}在{l}，是谁提的"
        return tie(
            f"听{a}讲{x}放在{l}|{a}说{x}还在{l}|{x}在{l}这句话是{a}说的|{a}告诉我{x}在{l}|{a}提到{x}会在{l}|有关{x}在{l}的消息是{a}说的",
            qu,
            fact(x, a, l),
        )
    if kind == "preference":
        return tie(
            f"我平时爱{j}|我最爱做的事是{j}|说到爱好，我喜欢{j}|有空的时候我就喜欢{j}|我喜欢的活动是{j}|{b}爱{k}，我爱{j}|我个人偏爱{j}|我偏爱{j}，{a}偏爱{k}",
            "我平时喜欢做什么|我的兴趣爱好是啥|我有什么兴趣|我最爱做的事情是什么|说说我的爱好|我闲下来喜欢啥|我乐意做什么|空闲时我爱干什么",
            fact("", j),
        )
    if kind == "scene":
        return tie(
            f"今天你扮演{a}，我来演{b}|演戏吧，我叫{b}，你叫{a}|这段你演{a}，我的角色是{b}|由我出演{b}，让你演{a}|我负责演{b}，{a}由你来演|让你饰演{a}，我演{b}",
            "在戏里你叫什么|这一场你扮演什么人|你演哪个人物|你的角色名字|分到你的是谁|剧里你的名字是啥|请问你叫什么",
            fact("", a),
        )
    if kind == "intention":
        return tie(
            f"{b}已经去{k}，{a}正计划{j}|{a}是想{j}，{b}已经{k}|计划去{j}的人是{a}|{a}说他准备{j}|{a}有意去{j}，{b}在{k}|{a}想试试{j}，{b}已经{k}了",
            f"谁打算去{j}|想{j}的是哪一个|谁准备要{j}|谁有意{j}|谁说想{j}|哪个人打算{j}",
            fact(j, a),
        )
    return tie(
        f"试了{j}不费劲，{k}太累了|{k}耗费体力，{j}比较轻松|对我来说{j}比{k}要省力|做过比较，{j}不太累，{k}真累|{k}很累，我还是觉得{j}轻松",
        "什么更轻松|想轻松点应该选什么|我没力气的时候选哪个|哪样不费劲|选什么不那么累|哪个省体力|我得省点力气，你建议选哪个",
        fact("", j),
    )


def initial(index, seed):
    t = pair(index, seed)[0]
    family = {"route": "where", "verify": "where", "update": "where"}.get(t.category, t.category)

    def shared(pool):
        for x in sorted(pool, key=len, reverse=True):
            if x in t.events[0] and x in t.question:
                return x
        raise ValueError("missing annotation")

    terms = {"where": OBJECT, "parcel": OBJECT, "emotion": CAST, "intention": HOBBY, "heard": OBJECT}
    subject = (
        shared(VOCAB[id(terms[family])])
        if family in terms
        else shared(CLOCK)
        if family == "meal"
        else ""
    )
    extra = shared(VOCAB[id(PLACE)]) if family == "heard" else ""
    address = (family, subject, extra)
    return (t.events[0], (address + (t.answer,),)), (t.question, (address + ("",),))


def annotated(row):
    text, facts = row
    label = 0 if not facts else 2 if facts[0][-1] else 1
    names = []
    positions = []
    for i in (0, 1):
        kind, *terms = facts[i] if len(facts) > i else ("none", "", "", "")
        names.append(FIELDS.index(kind))
        for value in terms:
            if value:
                start = len(list(symbols(text[: text.index(value)]))) + 1
                positions.extend((start, start + len(list(symbols(value))) - 1))
            else:
                positions.extend((0, 0))
    return text, [label, *names, *positions]

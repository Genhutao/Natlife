"""Generate independent narrative repairs, restatements and true topic shifts."""

from random import Random

from .listening import EVENTS
from .listening_course import Example, norm, pick
from .listening_spoken import blocks as replay

GROUPS = tuple(zip(EVENTS[::2], EVENTS[1::2], strict=True))
# Statements referring to a specific change. Wording is not available for inference.
PHRASES = (
    "被替换了|用的是另一份|我的东西还是被调换了|临时把我的换掉了|没有用上|没选我的|最后没用我的|改成别人的了|没采用|没用上|改用了另一稿",
    "采用了我的|我做的被留下了|没被换掉|用的是原来那一版|我的稿子被选上了|采纳了|用上了|他们照着我的做了|用了我的那份",
    "他们自己定了|没和我商量|我还没开口他们就定完了|没轮到我参与|他们跳过了我|根本没让我说话",
    "一起决定的|他们征求了我的意见|问了我才敲定|他们有听我的看法|跟我商量过了|讨论过才决定的",
    "功劳被抢了|最后还是没写我的名字|我的贡献被冒领了|那份成绩成了别人的|没有给我署名|就我没被提到",
    "有给我署名|我的工作得到肯定了|我做的部分被认可了|明确说了有我的一份|特意提到了我的贡献",
    "我被刷下来了|我被拒了|我没被选上|退的是我的稿|被淘汰的是我|没有过|我落选了|我才是没过的|我被退稿了|我们没有通过初选|是我被拒绝了",
    "我拿到名额了|入选的是我|我没被刷掉|是我考上了|有我的名字在榜上|我通过了|我的稿子中了|我入围了|我们拿到了机会|我才是被录取的那个",
    "他没赶来|她没有来|他没赴约|一直等不到人|她爽约了|到散场还没见着他|他没来找我|等了个空|人家没到",
    "按约定来了|他有来|她准时到了|后来人到了|我等到她了|他真的赴约了|对方准点到了|他是来了的",
    "是我被冤枉了|他们误会我了|我无辜被怪罪了|大家都怪我|被误解的人是我",
    "他们搞清楚了|我被还了清白|误会澄清了|他们相信我了|他们查明白了",
    "又多派了任务给我|我被要求多干活|事情又加给我了|我得替别人做事|事情更多了",
    "同事帮我分担了|有人帮我接手了|有人替我做了一些|他们帮我减轻了负担",
    "她没当回事|他不拿我的话当回事|她说我想太多|我被敷衍了|她说我太矫情|他根本就没听我说",
    "他们听进去了|她有耐心听我诉苦|他听懂我的心事了|她听我说到了最后|她能理解我了",
    "没有叫上我|我被落下了|我压根没接到邀请|他们没约我|唯独我没被邀请",
    "有邀请我的|他们专门叫我了|我也被约了|他们给我留了座位|他们叫上了我",
    "这下全白干了|我还得从头干起|之前做的都没了|全毁了|没能挽救回来",
    "救回来了|这回保住了|还有补救的机会而且办成了|最后抢救成功了|总算挽回了",
)
assert len(PHRASES) == len(EVENTS)


def lessons(r):
    def p(s):
        return pick(r, s)

    def mark(s, label):
        return Example(s, label, supervise=False)

    start = p(
        "|||嗯|对了|其实|等会儿|那个|不好意思|抱歉|哦|啊|哎|不对哦|刚刚|我才想起来|不是的|不不不|哎呀"
    )
    join = p("，|，|，| |。|……|、|！|，其实|，应该说|")
    if start:
        start += p("||，|，|。| ")
    end = p("|||||啊|呢|呀|吧|。|……|哦|了|。|啊。|！")
    repair = p(
        "刚才有点口误|我说反了|我讲反了|搞反了|弄错了|我刚刚说颠倒了|更正一下|纠正一下|上一句得改|我没讲清楚|刚才记错了|我刚说错啦|不对|我想改一下|打错字了|你理解错了|是我没表达清楚|更正下|我说的不准确|我口误了|刚才我弄混了|不对不对|我刚才把结果给弄反了|说反了|搞错了|我写错了"
    )
    g = r.randrange(len(GROUPS))
    a, b = GROUPS[g]
    old = r.choice((a, b))
    new = r.choice((a, b))
    body = p(PHRASES[EVENTS.index(new)])
    change = (
        start
        + repair
        + join
        + p("||||实际上|最后|其实|说准确点|结果是|正确的说法是|到最后|结果|后来")
        + body
        + end
    )
    yield mark(change, new), "ordinary", old, "correct", new
    direct = p(
        "事情正好反了|实际刚好相反|真实情况正好反过来|应该是相反的结果|结果恰好倒过来|我说得完全反了|我把结局说反啦|结果要反过来看|最终结果反过来才对|把刚刚的结果倒过来|把我刚才的结果反一下|说的跟实际情况正相反|得到的结果恰好相反|我把最后的结果搞反了"
    )
    # Only two-outcome situations have a licensed opposite. A retraction
    # by itself never creates a positive claim about a different outcome.
    flip = start + r.choice((direct, repair + join + direct)) + end
    pair = r.choice((3, 4, 3, 4, g))
    for val in GROUPS[pair]:
        inverse = GROUPS[pair][1 - GROUPS[pair].index(val)] if pair in (3, 4) else ""
        yield mark(flip, "other"), "ordinary", val, ("correct" if inverse else "clarify"), inverse
    q = (
        p(
            "你还记得|还记得|你能回忆起|你能复盘一下|你能讲讲|给我概括下|重新说一遍|你能总结一下|你明白|你能不能概括一下|说说看|回顾一下|你说一遍|你复述一下|你记不记得|我考考你，"
        )
        + p(
            "我刚刚的|刚才的|我之前那件事的|我方才说的|我讲的那件事的|这件事的|我刚讲的|最后的|那个|后来的|刚刚的|我更正后的|我这次的"
        )
        + p("事情|情况|故事|结局|结果|经历|遭遇|经过|最后结果|具体情况")
    )
    ask = r.choice(
        (
            q,
            p("我刚才|我刚刚|我前面|我之前|我方才|我究竟|最后到底|你还记得我刚|还记得我刚才")
            + p(
                "怎么说的|说了什么|讲了啥|说了点什么|讲了些什么|告诉你什么来着|碰到什么事了|有没有通过|到底怎么样了|遇到了什么|是怎么回事|讲了什么来着"
            ),
        )
    )
    yield mark(start + ask + p("|吗|没|吗？|来着|了吗|？|呀|呢|?"), "why"), "release", old, "recap", ""
    cancel = (
        p("刚刚|刚才|前头|上面|之前|前面|刚|刚刚")
        + p("讲的|那|说的|说过的|的|那段|说的那|和你说的")
        + p("故事|话|经历|事|事情|那段话|那件事|这件事|那段事|一切|一段|事儿|情况|内容")
    )
    fake = p(
        "我胡编的|编的|假话|我现编的|瞎编的|我乱说的|编出来的|我说着玩的|我杜撰的|虚构的|说着玩的|我随便编的|开玩笑的"
    )
    un = p("撤回|收回|作废|取消|撤销|抹掉")
    v = r.choice(
        (
            "我" + un + cancel,
            cancel + un,
            p("我想|我要|请你|麻烦|麻烦你帮我|你帮我|请帮我|我得") + un + cancel,
        )
    )
    erased = (
        start
        + v
        + join
        + p("都是|那是|是|全是|纯粹是|刚说的都是|那都是|那全是|那些是|全都是|这个是")
        + fake
        + end
    )
    yield mark(erased, "cancel"), "ordinary", old, "cancel", ""
    invalid = p(
        "不是你说的那样|不对啊|结果说错了|有个地方不对|你记岔了|你搞错了|你弄错了|你猜错啦|你刚才讲错了|你没听对|好像不太对|这话不准确|不是这么回事|你是不是理解错了"
    )
    yield mark(start + invalid + end, "other"), "ordinary", old, "clarify", ""
    quote = r.choice((change, erased, ask, flip))
    yield (
        mark(
            p(
                "他对我说|有人问我|她说|同事说|那人突然开口|翻译|请重复|请把这句转述一下|分析一下这句话|他说了一句|她告诉我"
            )
            + "“"
            + quote
            + "”",
            "other",
        ),
        "ordinary",
        old,
        "pass",
        "",
    )
    yield (
        mark(
            start
            + p("我还是|我一直|我心里其实|到现在还|我现在|我仍然|可我还是|我倒是|我心里却仍然|就是觉得")
            + p(
                "有点不安|紧张|害怕|忐忑|放心不下|踏实不下来|担心结果|焦虑|静不下心|心里没底|心神不定|放不下心|提心吊胆"
            )
            + end,
            "nervous",
        ),
        "ordinary",
        old,
        "pass",
        "",
    )
    done = p("好了|好啦|我说完了|讲完啦|轮到你说了|你讲吧|到你了|这事就这样|现在|嗯|那|说完了")
    opinion = p(
        "你怎么看|你怎么想的|说说你的看法|你有什么想法|你觉得呢|想听听你怎么看|有什么感想|想听听你的想法|你有什么感受|说说你的感想|你想说点什么|你说呢"
    )
    yield mark(done + join + opinion + p("||？|啊|呢|?|呀"), "open"), "release", old, "pass", ""
    yield (
        mark(
            opinion
            + join
            + p(
                "不要给我意见|我用不着建议|不必给方法|不需要你提建议|我暂时不想听建议|不用教我怎么做|不用给建议|不想听办法|陪着就成|不用想办法|我只需要安慰|只想让你听听|不需要建议"
            )
            + end,
            "hear",
        ),
        "release",
        old,
        "pass",
        "",
    )


def blocks(seed, width, samples, reserved):
    if width < 40:
        raise ValueError("batch too small")
    r = Random(seed + 52)

    def fresh():
        while True:
            yield from lessons(r)

    new = fresh()
    for old in replay(seed, width, samples, reserved):
        data = []
        while len(data) < width // 3:
            row = next(new)
            if len(row[0].text) <= 94 and norm(row[0].text) not in reserved:
                data.append(row)
        data.extend(
            (
                ex,
                when,
                r.choice(EVENTS),
                "cancel" if ex.label == "cancel" else "" if ex.label in EVENTS else "pass",
                "",
            )
            for ex, when in old[: width - len(data)]
        )
        r.shuffle(data)
        yield data

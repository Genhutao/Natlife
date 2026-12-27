"""Use near-identical propositions in questions, corrections and quotation."""

from random import Random

from .listening_course import Example, norm, pick
from .listening_edits_data import GROUPS, PHRASES
from .listening_edits_data import blocks as earlier

PREDICATES = (
    (
        "他们|评委|公司|甲方",
        "采用|选用|用上|留下|选中|保留|看上",
        "我的方案|我的|我做的|我那版|原来的版本|我这份",
    ),
    ("他们|大家|那几位", "听取|问过|采纳|征求", "我的意见|我的看法|我的建议"),
    ("同事|老板|那边|全组|老师", "提到|肯定|认可|表扬|感谢", "我的努力|我的贡献|我的付出|我"),
    ("我们|我|我这边|我那个朋友和我", "通过|考过|考上|过|入选|上榜|出线|过关|晋级|被录用|被选中", ""),
    (
        "他|约我的人|那个人|人家|那个朋友|她|对面|我朋友|对方",
        "来|赴约|露面|到|出现|赶来|过来|到场|守约|来找我",
        "",
    ),
    ("大家|他们|班里的人", "相信|误会|错怪|冤枉", "我|我说的|我的话"),
    ("搭档|同学|组里的人|其他人", "帮忙|帮我|接手|搭把手|来支援", ""),
    ("他|朋友|她|对方", "听明白|认真听|理解|听进", "我的心事|我说的|我的意思"),
    ("他们|大家|几个人|同事", "喊|叫|约|带上|邀请", "我|我一起|我过去"),
    ("那件事|我做的东西|之前的心血|成果", "挽救回来|救回来|保住|挽回|补救回来|找回来", ""),
)
assert len(PREDICATES) == len(GROUPS)


def examples(r):
    def p(s):
        return pick(r, s)

    prefix = p(
        "||||刚才|说到最后|所以说|那么|你说说|根据前面说的|换个问法|我问的是|那到底|你还记得|我刚才讲了|记不记得|你觉得|我想知道|所以呢|那|我再问你一下|话说|我想考考你|你能告诉我"
    )
    sep = p("，|，|。| |……|，嗯，|！|；|啊，|")
    begin = prefix + (p("||，|：| ") if prefix else "")
    finish = p("|||。|！|……|呢|呀|吧|啦|！|哦")
    qm = p("|||？|？|?|啊|呢|呀|啊？|呢？|呀？")
    k = r.randrange(len(GROUPS))
    old = r.choice(GROUPS[k])
    who, v, noun = [p(x) for x in PREDICATES[k]]
    who += p("||||最后|后来|究竟|到底|到最后|最终|这一次")
    base = who + v + p("||了") + noun
    a = r.choice(
        (
            base
            + p(
                "了没|了没有|没啊|了吗|过吗|没有|没|了嘛|还是没"
                + v
                + "|了还是没"
                + v
                + "|了是不是|了吗还是没"
                + v
            ),
            who
            + p(
                "有没|到底有没|到底有没有|是不是|有没有|有没能|是否|有没有真的|有没有去|究竟是有还是没有"
            )
            + v
            + noun,
            who + v + p("不|没") + v + noun,
            who + "是" + v + p("了|") + "还是没" + v + noun,
            who
            + p("没|没有|不是没|不是已经|有")
            + v
            + noun
            + p("么|吗|了么|是吗|对吗|吧？|对不对|是不是|是吧"),
        )
    )

    def row(text, label, act, fact="", context=old):
        return (
            Example(text, label, supervise=False),
            "release" if act == "recap" else "ordinary",
            context,
            act,
            fact,
        )

    yield row(begin + a + qm, "why", "recap")
    result = r.choice(GROUPS[k])
    actual = p(PHRASES[2 * k + GROUPS[k].index(result)])
    correct = p(
        "再说明一次|抱歉|弄反了啊|前面记岔啦|刚刚那句需要改|我有点记混了|我漏了一点|不对啊|结果有误|不对呀|订正一下|啊写错了|我搞混了|差点忘了改口|我得更正下|准确来说|等一下啊|哦等等|这回我改口了|重说一次|是这样|我刚才口误|不好意思啊|不对，是这样的"
    )
    yield row(
        correct
        + sep
        + p("||事情是|实际上|其实|真正的情况是|结果|后来|实际上是|最后|明明|情况是")
        + actual
        + finish,
        result,
        "correct",
        result,
    )
    yield row(
        p("我是不是说过|我之前说的是|我说的是不是|难道是|我有说过|你还记不记得|你记得是")
        + actual
        + p("吗|对不对|还是不是|对么|对吧|了么|这件事吗|对吗|是吗|？|没")
        + qm,
        "why",
        "recap",
    )
    quote = r.choice(("“" + actual + "”", "‘" + actual + "’", "「" + actual + "」", actual))
    yield row(
        r.choice(
            (
                p(
                    "翻成英语|请把下面这句话重复一遍|改写|那人说|我听她讲|演一段|这句是|分析这段|他说|这是个例子|小丁说|比如有人说"
                )
                + sep
                + quote,
                quote
                + p("怎么翻译|是个例句|这几个字怎么打|念一下|你能换种说法吗|是什么意思呀|是他的台词"),
            )
        ),
        "other",
        "pass",
    )
    point = p("结局|事情|经过|经历|结果|遭遇|事|那段话|情况|故事|最后一步|那个事|这事|那件事")
    when = p("前面|昨天|方才|先前|当时|原先|之前|刚才|刚刚|刚|刚说完|这里")
    recap = r.choice(
        (
            p(
                "你还记不记得|你记得|说一下你记得的|帮我理理|说来听听|你来讲讲|可以梳理一下|愿意归纳一下|你能说出|说说看|概括一下|复盘下|再讲一讲|简单讲下"
            )
            + p("|我|我|我")
            + when
            + p("说的|讲的|提的|提过的|告诉你的|说过的|说到的|聊的|谈的|说完的")
            + point,
            p("|我|我")
            + when
            + p("讲过|说过|说了|谈了|讲了|聊了|跟你说了|说的|讲的|提到了")
            + p(
                "是啥|是什么来着|什么事情|什么啊|个啥|件啥事|点什么事|什么|些啥|是怎么来的|哪件事|什么事"
            ),
            p("我最后|那后来|到最后|最后事情|到头来|这回|这次我|所以我|我那件事")
            + p(
                "是个啥情况|怎么样了|是个什么情况|结果是啥|怎么样来着|怎么了|具体怎样|结果如何|到底怎么了|是怎么一回事|结局呢|到底如何|结局怎样"
            ),
        )
    )
    yield row(begin + recap + qm, "why", "recap")
    wrong = p("理解|记忆|判断|解读|想法|说法|结论|解释|猜测")
    neg = p("没|没有|完全没|好像没|可能没|大概没|是不是没|估计没|似乎没")
    flaw = p(
        "不准|不对|有误|不太对|不正确|偏了|不对劲|有偏差|有点偏|错了|有点出入|出问题了|不太准确|不符合实际|跟事实不符|好像不大对头"
    )
    challenge = r.choice(
        (
            p("你的|你的那个|刚才你的|我看你的|我认为你的")
            + wrong
            + p("||有点|可能|似乎|恐怕|好像|显然")
            + flaw,
            p("你|你这次|你刚才|感觉你|我觉得你|恐怕你")
            + neg
            + p(
                "听清我的意思|听明白|听懂我说的话|听清楚|想对|说对|讲对|理解对|领会我的意思|理解到位|听真切|记对"
            ),
            p("你|你刚才|我看你|你可能|感觉你|你好像|看样子你")
            + p("说|记|听|猜|想|理解|讲|看|会")
            + p("岔了|错了|错了吧|偏了|差了|反了吧|歪了|串了"),
            p(
                "不是这个意思|这可不对|和我说的不一样|这不符合我说的情况|不太像我说的|不是这样子的|这对不上|这个说法和实际不符|我可没那样讲|我说的可不是这意思|不是我说的那个意思|你搞混了吧|这不太像吧|听错了吧"
            ),
        )
    )
    yield row(begin + challenge + finish, "other", "clarify")
    opp = p("相反|颠倒|刚好相反|正相反|完全相反|倒过来|反着来|反的|反过来")
    reversed_ = r.choice(
        (
            p("我|我刚|我之前|我一开始|是我")
            + p("说|讲|写|表述|转述|记|表达")
            + p("反了|颠倒了|反啦|得和事实相反|了个相反的结果"),
            p("结果|实际|实际上|真实结果|结局|事实")
            + p("是|要|得|和我说的|和刚才|刚好|恰好|其实是|却是")
            + opp,
            p("把|我把|我好像把|前面我把|上面我把|我刚才把")
            + p("结果|结局|后来的结果|最后那段|实际情况|那事|第一句|上一句|前面那句|最后那句")
            + p("弄反了|说颠倒了|讲反了|给搞反啦|颠倒了|说倒了|给写反了|记成相反的了"),
        )
    )
    twin = r.choice((3, 4, 3, 4, k))
    for rev, last in (GROUPS[twin], GROUPS[twin][::-1]):
        tag = "correct" if twin in (3, 4) else "clarify"
        yield row(begin + reversed_ + finish, "other", tag, last if tag == "correct" else "", rev)
    withdraw = p("收回|撤销|撤回|取消|抹掉|作废|不算|算我没说|不要当真|别当真|不要信|别信|别当成真事")
    fake = p(
        "虚构出来的|并不真实|我随口编的|闹着玩的|我拿来举例的|个假设|虚构的例子|假的|我编来玩的|随便讲的|个谎话|我想象出来的|个玩笑|编出来逗你的|胡乱编的|我自己编的|个假故事|我随便想的|瞎扯的"
    )
    target = when + p("说的|讲的|聊的|的|那段|那件") + point
    denial = p("都是|就是|实际是|也只是|不过是|纯粹是|是|本来是|只是|其实是") + fake
    erased = r.choice(
        (
            target + denial,
            target + denial + sep + withdraw,
            p("我|那就|我打算|我还是要|全部|通通|我现在要") + withdraw + target + sep + denial,
            denial + sep + withdraw + target,
            target + withdraw + sep + denial,
        )
    )
    yield row(begin + erased + finish, "cancel", "cancel")
    real = p(
        "不是编的|是真的|我没瞎扯|没有撒谎|我可没说反|不是假的|我没乱说|确有其事|没说错|没有弄反|我说的没错|真没有瞎说|不是开玩笑|就是那样|你没记错|你也没听错|你理解得没错|说的就是这样|我是认真的"
    )
    yield row(begin + p("||这件事|我说的|刚才的事|这回|以上") + real + finish, "other", "pass")
    yield row(
        begin
        + p(
            "假如我|我以后要是|要是|万一|假设有人|如果我哪天想|你会不会|或者只是|倘若我|他说想|换一个人说他想"
        )
        + r.choice((withdraw, challenge, reversed_))
        + p("怎么办|呢|会怎样|可以吗|的话|有什么办法|有没有关系|有用吗")
        + qm,
        "other",
        "pass",
    )
    anxious = (
        p("我|我倒是|我仍然|我现在|心里|我心里|可我|其实我|说来奇怪我|自己却|回家后我|我依然|结果我")
        + p("总是|怎么也|一直|还是|始终|还|仍然|依旧|到现在都|到现在还|可就是|却")
        + p(
            "不踏实|安不下心|没底|睡不安稳|有点慌|没办法放心|没法安心|有点担心|有些紧张|静不下心来|有点忐忑|觉得不安|安心不下来|踏实不了|放不下心"
        )
    )
    yield row(anxious + finish, "nervous", "pass")


def blocks(seed, width, samples, reserved):
    if width < 42:
        raise ValueError("expected a mixed batch")
    r = Random(seed + 419)

    def fresh():
        while True:
            yield from examples(r)

    extra = fresh()
    for row in earlier(seed, width, samples, reserved):
        supplement = []
        while len(supplement) < width // 3:
            case = next(extra)
            if 0 < len(case[0].text) <= 94 and norm(case[0].text) not in reserved:
                supplement.append(case)
        batch = row[len(supplement) :] + supplement
        r.shuffle(batch)
        yield batch

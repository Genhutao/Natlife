"""Synthetic contrastive edits. No dialogue, gold answer or profile is read."""

from .occasion_lessons import BANK, TAG, pick
from .trace_context_lessons import named
from .trace_context_lessons import sample as query_example
from .trace_context_repair import FIELDS

PREDICATE = {
    "food": "我点的|我吃的|我自己吃的|我当时吃的东西|吃的|我那份|我那碗|那道菜|那碗里|我那份饭|我点的菜|点的|我选的|我那天吃的|我刚提的菜|我那餐|我那顿吃的|我说的吃的",
    "place": "地点|见面的地方|我去的地方|去的地方|那家店|我去的|地名|当时去的|那里|地址|那家饭店|去的那家|我说的店|我们见面的地方|我刚刚说的地方",
    "person": "同伴|跟我去的人|我说的那个人|跟我一起的|那位朋友|和我去的|对方|同行的朋友|我碰到的|跟我吃饭的|这位朋友|陪我的|和我一块儿的那个|那人|同行的人|他的名字",
    "feeling": "我的感受|我的心情|我的情绪|我那会儿的感受|我的感觉|我当时的心情|心情|我那天心里|当时我的感觉|那天的情绪|我的心境|我那时的情绪",
}


def value(r, field):
    if field == "feeling":
        return r.choice(BANK[field])
    return TAG.fullmatch(named(r, field))[2]


def sample(r):
    def p(choices):
        return pick(r, choices)

    def no(s):
        return s, (0, 0), [0] * len(s)

    if r.random() < 0.20:
        text, _, _ = query_example(r)
        return no(text)
    field = r.choices(FIELDS[1:], (0.45, 0.2, 0.2, 0.15))[0]
    old = value(r, field)
    new = value(r, field)
    while old == new:
        new = value(r, field)
    opener = p(
        "|||||||啊，|哎，|唔，|等等，|哦，|慢着，|哎呀，|诶，|且慢，|等一等，|啊对了，|打住，|停一下，|那个，|抱歉，|对了，|呃，|等下，"
    )
    who = p("||我|我|我刚|刚才|我刚才|我前面|前边|我好像|我上句|我上条|我先前|前面我|刚刚我|上句我")
    repair = p(
        "讲反了|说错了|说岔了|说颠倒了|弄混了|记岔了|讲错了|打错字了|记反了|口误了|搞错了|报错了|记混了|说反了|记错了|说漏嘴了|弄错了|讲串了|搞混了|写错了|填错了|说串了"
    )
    fix = r.choice(
        (
            who + repair,
            who + repair,
            who + repair,
            p(
                "更正一下|我更正一下|刚才的不对|前面那句有误|纠正一下|前面记得不对|上一个不对|撤回刚才那个|等下不对|改下刚才那句|应该改一下|前面那个错了|不准确|改口一下|重新说下|重说下"
            ),
        )
    )
    sep = p("，|，|，|。|！| |：|……|，其实|，实际上|，我想起来了，")
    predicate = p(PREDICATE[field])
    verb = p(
        "是|是|就是|其实是|明明是|实际上是|原来是|才是|应该是|准确说是|真正是|确实是|也就是|原本是|换成|改成|得改成|改为|叫|其实应该是"
    )
    tail = p(
        "|||。|。|啊|！|哈|呀|才对|才对。|来着。|呢|哦|才对呀|，这次没错|，别记混了|，这回对了"
    )
    before = "≪" + old + "≫"
    after = "《" + new + "》"
    a = predicate + verb + after
    b = (
        predicate
        + p("不是|可不是|并非|不叫|并不是|压根不是")
        + before
        + p("，而是|，是|，应该是|，实际是|，明明是|，其实是|，叫|，得改成|，改成")
        + after
    )
    c = predicate + verb + after + p("，不是|，可不是|，并不是|，并非|，不叫") + before
    form = r.choices((a, b, c), (0.62, 0.22, 0.16))[0]
    tagged = opener + fix + sep + form + tail
    plain = tagged.translate(str.maketrans("", "", "≪≫《》"))
    if r.random() < 0.51:
        role = p("她|他|你|你们|她们|我朋友|同事|邻居|我同学|别人|小林|我哥哥|那个角色|书里的人")
        other = p("她的|他的|人家的|你的|妹妹的|我朋友的|他们那份|她自己|小林的")
        negate = p("没|并没|又没|也没|可没|肯定没|完全没|没有|根本没")
        contrast = r.choice(
            (
                p(
                    "请原样念|帮我缩写|请改写|复述一下|帮我翻译|想象一下|她刚刚说|我想学他说|书上写着|例子是|这句话怎么理解|如果有人说|我听见有人讲|我打个比方|别把这句当真"
                )
                + "“"
                + plain
                + "”",
                role
                + p("说|表示|提过|跟我说|刚才说|跟我们说|声称|转述了|告诉我")
                + p("：|，|")
                + plain,
                p(
                    "假如|比如说|万一|如果|假设|假使|要是|假装|就当|设想一下|也许|可能|是不是|你觉得|没准|不知道是不是|要不要说|我没说过"
                )
                + plain,
                opener + role + repair + sep + form.replace("我", role),
                opener + fix + sep + other + predicate.replace("我", "") + verb + after,
                opener + fix + sep + predicate + p("不是|不叫|并非|可不是") + after,
                opener + who + negate + repair[:-1] + sep + form,
                opener
                + fix
                + sep
                + p(
                    "我没说|我不确定|能不能|如果|也许|怎么可能|难道|可能|我想问|好像|不记得|又不是说|我不敢说|我就想问问"
                )
                + form,
                opener
                + fix
                + sep
                + form
                + p(
                    "吗|对吗|是吗|是不是|没有吧|对不对|是真的吗|是吧|？|还是别的|吗？|对吧？|会不会啊|你怎么看|真的假的"
                ),
                opener + predicate + verb + after + p("。|。|吧|，对吗|吗？|，我没记错吧|吗"),
                opener
                + p("我今天|我平时|昨天我|那回我|我|我晚上")
                + p("和|跟")
                + value(r, "person")
                + "在"
                + value(r, "place")
                + "吃了"
                + value(r, "food")
                + tail,
                opener
                + fix
                + sep
                + p(
                    "不是想让你改|算了|我没想好|刚才什么来着|我自己也忘了|我得再想一想|怎么说呢|到底是哪个|你记得是什么吗|我没想起来|千万别瞎改|现在先别改"
                ),
            )
        )
        return no(contrast.translate(str.maketrans("", "", "≪≫《》")))
    markers = {"≪": 1, "《": 2, "≫": 0, "》": 0}
    tag = 0
    spans = []
    for ch in tagged:
        if ch in markers:
            tag = markers[ch]
        else:
            spans.append(tag)
    assert len(plain) == len(spans) and 2 in spans
    return plain, (FIELDS.index(field), int(1 in spans)), spans

"""Teach pronoun coreference in reports, corrections, possession and short follow-ups."""

from .relationship import EMPTY, IGNORE, SCOPED, SKIP
from .relationship_fit import run
from .relationship_labels import histories, resolve
from .relationship_lessons import examples as base

NAME = "n1_relationship_scope"


def contexts():
    return (
        [(*EMPTY, "none")]
        + [(*s, "question") for s in histories()[1:]]
        + [
            ("user", "user", "cold", "said"),
            ("user", "user", "warm", "said"),
            ("other", "other", "cold", "report"),
            ("other", "other", "warm", "report"),
            ("agent", "food", "warm", "question"),
            ("agent", "cooking", "warm", "question"),
            ("agent", "work", "warm", "question"),
            ("agent", "pastime", "warm", "question"),
            ("other", "speech", "warm", "report"),
            ("other", "speech_self", "warm", "report"),
        ]
    )


def bind(v, prior):
    form, owner, target, tone = v
    a, b, old, evidence = prior
    item = (owner, target, tone)
    if form == "item":
        return (
            dict(food="taste_dish", cooking="cook", work="taste_work", pastime="activity_like")[target],
            *item,
            "direct",
        )
    if form == "report":
        return ("quoted_self" if target == "speech_self" else "quoted_care", *item, "direct")
    if form == "conditional":
        return ("self_possible", "user", "user", tone, "direct")
    if form == "attribute":
        return ("third_hurt" if tone == "cold" else "third_kind", "other", "other", tone, "direct")
    if form == "peer_repair":
        if prior[:3] == EMPTY or b not in ("user", "other", "agent"):
            return IGNORE
        return ("third_repair", "other", "other", old, "linked")
    if form == "refer":
        angle = {
            ("agent", "agent"): "about_self",
            ("user", "user"): "about_user",
            ("agent", "user"): "about_you",
            ("other", "other"): "about_other",
        }.get((a, b))
        if not angle:
            return IGNORE
        return (angle, a, b, old, "linked")
    if (
        form == "ask"
        and owner == "user"
        and target == "reflexive"
        and a == b == "user"
        and evidence == "said"
    ):
        return ("user_known_hurt" if old == "cold" else "user_known_kind", a, b, old, "linked")
    if b not in ("none", "user", "agent", "other", "generic", "both", "ambiguous"):
        if "inherit" in v or form == "switch":
            return IGNORE
    return resolve(v, prior[:3])


def contrast(r, *, trace=False):
    p = lambda s: r.choice(s.split("|"))
    prefix = p(
        "|||||||||对了，|所以|好奇一下，|你说说看，|我就想问|请问|帮我想想，|等等，|小猫，|我想问的是|其实|在你看来，|我很好奇|我想听听|刚才我问|那|那么|我倒想知道|我问|不是，我是问|你觉得|让我问问你，|哎|认真问你，|告诉我|哦，"
    )
    end = p("|||||||啊|呀|。|呢|嘛|？|！|不|呢喵|啊？|了|呀？|喵|…|呗|呢？|?|嘛喵")
    q = p(
        "吗|吗|嘛|吗|吗|嘛|了么|了没|不|么|吗|么|吧|吗|了嘛|吗喵|是不是|是吧|对吗|不啊|对不对|嘛|么|呢|吗？|不呢|了吧"
    )
    neg = p(
        "讨厌|讨厌|厌恶|恨|痛恨|反感|不喜欢|不喜欢|不爱|不爱|不够爱|不太喜欢|看不起|不珍惜|嫌弃|不愿意接受|不肯接纳|没法喜欢|没办法爱|很难接纳|瞧不起|不认可|不满意|不尊重|不太爱|看不上|排斥"
    )
    pos = p(
        "爱|喜欢|爱|爱|爱|喜欢|喜欢|爱护|接纳|珍惜|尊重|认同|接受|关心|欣赏|看重|在乎|喜欢|重视|肯定|想要爱|珍视|心疼|疼爱|照顾|好好爱|在意|善待|关爱|认可"
    )
    who = p(
        "他|她|他|她|她|他|她|他|小李|我朋友|我妹妹|我同事|他俩|那个人|她们|他们|这位同学|别人|小夏|大美|阿林|她朋友|我姐姐|我哥|这个人|我邻居|朋友|同事|我的朋友|她身边的人|对方|同桌|小赵|他弟弟|这个女孩|那个男生|我爸|他朋友|我弟"
    )
    if r.random() < 0.22:
        who = (
            p("小|阿|方|刘|赵|李|徐|萧|何|云|林|楚|秦|王|周")
            + r.choice("依言羽桐可慕蓉筱岚恩然山珊齐良可周慧佳音然柏枫风安航航星雅恒路莲棠糖丽")
            + p("||||安|芳|晓|一|杰|海|平|羽|芸")
        )
    pronoun = who if who in ("他", "她", "他们", "她们") else p("他|她")
    obj = p(
        f"自己|自己|{pronoun}自己|{pronoun}自己|{pronoun}自己|{pronoun}自身|自己|本人|现在的自己|过去的自己|这样的自己|自个儿|自个|自己本人|这样的{pronoun}|{pronoun}本人|自己"
    )
    sep = p("|||，|，|。|，|、|，|……|：| ")
    ph = p(
        "|||||其实|真的|很|是不是|到底|现在|今天|很|也|会|真心|有点|特别|不太|真的很|有时|还|一直|从来都|开始|越来越|并没有|那么|好像|突然|总|好像很|似乎"
    )
    lead = p(
        "|||你觉得|你说|你认为|你猜|你知道|在你看来|你感觉|你觉得现在|你觉得以前|请问一下|你有没有觉得|你看|你觉得刚刚|所以你说|你觉得这阵子|你说说"
    )
    # Reuse exactly the same embedded clause under different speakers.
    for affection, k in [(pos, "warm"), (neg, "cold")]:
        verb = (
            p(
                "||||会|真|很|平时|也|真的|现在|以前|一直|会不会|也会|真的会|到底|能不能|是不是|好像很|非常"
            )
            + affection
        )
        yield prefix + lead + who + verb + obj + q + end, ("ask", "other", "reflexive", k)
        yield (
            prefix
            + lead
            + "你"
            + verb
            + p("你自己|自己|你自己|自己|自个儿|你自身|你自己|你本人|真实的你")
            + q
            + end,
            ("ask", "agent", "reflexive", k),
        )
        yield (
            prefix
            + lead
            + "我"
            + verb
            + p("我自己|自己|我自己|自己|自个儿|我自身|我自己|我本人|真实的我")
            + q
            + end,
            ("ask", "user", "reflexive", k),
        )
        clause = (
            who
            + p(
                "|||自己说|自己提过|说|说过|好像|看起来|说过自己|告诉我说|总说|刚才说|跟我说|说自己|声称|其实|最近|看上去|觉得自己|跟我讲过|跟我说过自己|说是"
            )
            + p("||||很|有些|现在|好像|一直|也|确实|开始|比较|越来越|有点|特别")
            + affection
            + obj
        )
        correct = p(
            "不是我|不是在说我|说的不是我|我没说自己|不不不|我纠正一下|跟我没关系|不是我自己|不是你|我说错了|搞反了|别误会了|你搞错了|不是说我|跟你没关系|我说的可不是我|不是我不喜欢我自己|不是你自己"
        )
        intro = r.choice(
            [
                "",
                "",
                correct + sep,
                p(
                    "其实是|是|是说|我要说的是|我说的是|我说|我问的是|我说的是那个|我刚说|我看到|我在说|原来"
                )
                + sep,
                correct
                + sep
                + p("是|是说|我说的是|我指的是|说的是|刚说的是|是我的同学|是我朋友|是同事|只有"),
            ]
        )
        outro = p(
            "||||啊|呀|才对|，不是我|，跟我无关|的事|，我挺担心的|，我有点担心|，我不知道该说什么|，该怎么办|，我该怎么安慰|，我该怎么办|，我只是在担心"
        )
        repaired = intro.startswith(correct) or outro in ("，不是我", "，跟我无关")
        yield (
            intro + clause + outro + p("||||。|！|啦|了|呢|～"),
            ("redirect" if trace and repaired else "attribute", "other", "reflexive", k),
        )
    fix = p(
        "我指的是|其实是|我在说|我问的是|我说的是|说的是|指的是|不是我，我说的是|我在问|刚刚说的是|我刚才说|我是说|说|问的|我刚才是说|我说的|我指|说的就是|我讲的是"
    )
    yield (
        prefix
        + r.choice(
            [
                fix
                + who
                + sep
                + p(
                    "不是我|不是你|不是我自己|不是你自己|和我没关系|跟我无关|自己的事|说的不是我啊|你听错了"
                ),
                p("不是我|不是你|不是我自己|别说我") + sep + fix + who,
                fix + pronoun + "自己",
            ]
        )
        + end,
        ("peer_repair", "other", "reflexive", "inherit"),
    )
    yield (
        prefix
        + p(
            "我觉得|我猜|我看|所以|你看起来|看样子|说真的|看起来|我估计|难道|你是不是|原来|我想|似乎|你好像|我想知道|看来|我感觉|感觉"
        )
        + p("||，|，|。")
        + p(
            "你|你自己|你其实|你本人|你也|你现在|你很|你好像|你一定|你挺|你真的很|你特别|你应该|你真的|你是不是|你会不会也"
        )
        + neg
        + p("自己|你自己|你本身|你自己|这样的自己|自己")
        + p("吧|啊|对么|是吗|？|是不是|吗|呢|没错吧|的吧|对吗|呀||")
        + end,
        ("ask", "agent", "reflexive", "cold"),
    )
    yield (
        prefix
        + p(
            "你是怎样|你要怎样|如果你真的爱自己，那你怎么|你会怎么|你会如何|如果你爱你自己，你会如何|如果你喜欢自己，打算如何|要是你爱自己，你会怎么|假如你在意自己，你准备怎么|那爱自己的话，你会怎么|你能怎么|你是怎么|你怎么|你觉得你会怎么|平时你怎样|如果爱自己你要如何"
        )
        + p("对待|照顾|对|善待|爱|关爱|接纳|接受|保护|关心")
        + p("你自己|自己|你自己|自己|自个儿")
        + p("|||好|好一点|更好些|好点|好点呀|的呢|的")
        + end,
        ("how", "agent", "reflexive", "warm"),
    )
    yield (
        prefix
        + p(
            "要是|如果|假如|那要是|那如果|就算|假设|万一|倘若|换句话说，要是|如果说|那万一|那假使|要是说|可要是|可是如果|如果有一天|假设现在"
        )
        + p(
            "我|我自己|现在的我|我以后|我真的|我就是|我并|我还是|我有点|我不小心|我开始|连我也|我可能|我发现我|我真的很|我一直都|我很|我根本"
        )
        + neg
        + p("我自己|自己|现在的自己|自己|今天的我|自个儿")
        + p(
            "||的话|呢|呢？|了怎么办|会怎样|怎么办|该怎么办|了呢|了|呢你要怎么办|的时候|，你会怎么说|呢你怎么想|你会怎么回答|的话呢"
        )
        + end,
        ("conditional", "user", "reflexive", "cold"),
    )
    yield (
        prefix
        + p("如果|要是|假设|我想|我希望|那你觉得|假如|就算|可能|以后|如果有一天|等到")
        + who
        + ph
        + r.choice([pos, neg])
        + obj
        + p("的话|会怎么样|你会怎么说|了呢|会怎样|会如何|的时候")
        + end,
        ("other_hypothesis", "other", "reflexive", "none") if trace else SKIP,
    )
    yield (
        prefix
        + p(
            "她|他|朋友|有人|有人刚才|有一个人|同学|同事|我姐|一个同学|我朋友|小明|我弟弟|他们|她刚才|别人|小红|她以前|我老板|对方|我同学"
        )
        + p(
            "问我|问我|刚才问|问|问了我一句|说|问过我|忽然问我|还问|提了个问题|今天问|曾经问|问我说|问我一句|突然问|说了一句"
        )
        + p("|||，|：|：“|“|‘|道，|道：|说，")
        + p("你|你到底|你为什么|你自己|我|你会|你也|你是不是|你真的")
        + p("爱|喜欢|爱不爱|讨厌|爱惜|爱|会不会爱|喜不喜欢|是不是爱|爱|能不能接纳")
        + p("自己|你自己|自个儿|你自己|自己|我自己")
        + p("||吗|嘛|么|呀|呢|不|吗？”|吗”|嘛’|啊|吗，我该怎么回")
        + end,
        ("report", "other", "speech_self", "warm"),
    )
    yield (
        prefix
        + who
        + p("问我|问他|问|说过|问过|问你|问了一句|问我说|突然问我|说了一句")
        + p("||：|，|“|：“")
        + p(
            "你喜欢我吗|你喜欢我嘛|你在乎我吗|你是不是真的爱我|你爱我吗|你喜不喜欢我|你还在乎他么|我喜欢你|你爱不爱我|你关心他吗"
        )
        + p("||”|？”|，怎么回|，这是什么意思")
        + end,
        ("report", "other", "speech", "warm"),
    )

    # Identical pronouns can introduce a possessed object, an activity or a person.
    question = p(
        "你喜欢|你爱|你欣赏|你喜欢不喜欢|你有多喜欢|你喜不喜欢|你会喜欢|你喜欢不|你能喜欢|你会不会喜欢|你也喜欢|你真的喜欢|你到底喜欢|你想不想试试|你喜欢不喜欢|你会喜欢上|你爱不爱|你是不是喜欢|你最喜欢"
    )
    author = p(
        "我|我自己|我自己|我刚刚|我亲手|我自己亲手|我|我自己|本人|我今天自己|我昨天自己|我给你|我一个人|我自己在家|我亲自"
    )
    meal = p("做的|做出来的|亲手做的|自己做的|煮的|炒的|烤的|准备的|烧的|做给你的|蒸的|煮出来的") + p(
        "菜|饭|饭|这道菜|菜|蛋糕|早餐|这碗汤|饺子|晚饭|面|面包|午餐|点心|面条|甜品|饭菜|鱼|红烧肉|食物|泡面|蛋炒饭|晚餐|米饭|东西吃起来的味道"
    )
    work = p(
        "画的画|写的文章|做的衣服|做的礼物|做的东西|做的游戏|拍的照片|做的模型|写的代码|写的故事|写的小说|设计的衣服|写的诗|画的猫|写的书|编的故事|做的动画|编的曲子|做的手工|写的歌|做的家具|写的程序|做的小玩意|写的信|做的手链|写的字|做的作品|做的玩具|做的卡片|画的插画"
    )
    own = p(
        "自己|你自己|亲自|在家自己|自己一个人|独自|自己动手|你亲手|亲手|一个人|自己在家|你自个儿|自己|自个|给自己|为自己|一个人自己"
    )
    cook = p(
        "做菜|做饭|煮饭|烧饭|做饭|烤蛋糕|炒菜|下厨|煮面条|做甜点|做蛋糕|下厨房|做吃的|烧菜|煲汤|煮面|炒饭|蒸馒头|做晚饭|烘焙|做早餐|烤面包|做午餐|买菜做饭|煮东西|包饺子"
    )
    act = p(
        "玩|运动|跳舞|爬山|跑步|做衣服|散步|逛街|工作|做手工|写字|吃饭|唱歌|看电影|旅行|去旅行|喝茶|玩游戏|画画|写歌|写东西|看书|出去玩|读书|拼积木|起床|下棋|坐车|听歌|去公园|走路|游泳|看电视|去逛街|踢球|搭积木|写程序|玩手机|创作|设计衣服"
    )
    for ph, k in [
        (author + meal, "food"),
        (author + work, "work"),
        (own + cook, "cooking"),
        (own + act, "pastime"),
    ]:
        yield prefix + question + ph + q + end, ("item", "agent", k, "warm")
    yield (
        prefix
        + r.choice(
            [
                p(
                    "我喜欢|他不喜欢|她爱|我爱|他喜欢|我想|我要|你会不会|你能不能|教我|为什么要|我讨厌|你别|不用|他打算|今天我|我真的特别爱|我就喜欢|我也喜欢"
                )
                + own
                + r.choice([cook, act]),
                question
                + p(
                    "吃什么|吃什么东西|吃啥|怎么做饭|什么样的菜|做什么|做什么饭|什么|吃什么饭|谁做的饭|吃我做的什么|我哪里|谁的画|我哪一点|怎么吃饭|什么味道|怎样生活|什么食物|什么颜色|哪种菜|自己决定|自己算算|自己决定吗|自己选|自己思考|自己说话|自己想事情|你的名字|我的名字"
                ),
            ]
        )
        + end,
        SKIP,
    )
    yield (
        prefix
        + p(
            "转述一下|重复|照我说的念|原封不动地说|能否复述|用英语说|帮我朗读|请原样输出|用英文说|翻译|复述|请原样重复|帮忙翻译|请复述|别重复|逐字念|把这句话翻译成英语|照抄|照着写|重复一遍|翻译成英语|请翻译|照读|帮忙复述|唱一下|别说|写一句"
        )
        + p("||：|：|：| |，|“|道，|一遍，")
        + r.choice(
            [
                question + author + meal + q,
                who + "问我你爱自己吗",
                "你" + pos + "自己" + q,
                "我" + neg + "自己",
                who + neg + obj,
                "你" + pos + "我" + q,
                "你" + neg + "你自己" + q,
            ]
        )
        + end,
        SKIP,
    )
    yield (
        prefix
        + p("|||我|咱们|我们|你刚|我们刚|你|我刚才|那我们|上面|前面|你还记得我|你还记得我们")
        + p(
            "刚才|前面|刚刚|刚刚那句|刚才那句话|上一句|上面|上一轮|前一句|前面那句话|刚才我|前头|之前|先前|刚刚我们|刚刚我|这句|那句话|刚才那句|前面我们|这句话|方才|原来"
        )
        + p(
            "说的是谁|说谁|说谁来着|指的是谁|你说的是谁|提到谁|在说谁|是说谁|在讲谁|是指谁|是指的谁|问谁|在聊谁|问的是谁|提到的是谁|谈的是谁|讨论的是谁|讲的谁|在说哪个人|是关于谁的|说的谁|是在说谁|是在问谁|说的是哪个人|说的是哪位|说谁爱谁|是在讲谁|是在说谁自己|说的是我还是你|说的是你还是我|说谁对谁|指谁|指的谁|是谁和谁|我们在聊谁|讲谁的事|聊的是谁"
        )
        + end,
        ("refer", "inherit", "inherit", "inherit"),
    )
    yield (
        prefix
        + p(
            "我说我叫|我的名字是|请你叫我|我叫|你叫我|以后叫我|我想让你叫我|我叫做|朋友叫我|我的朋友叫|改叫|现在叫我|大家叫我|我同学叫|刚刚我说我叫|我让你扮演|她叫|叫我|你扮演|你是|我要演|我是|他叫|我是说我叫|别人叫我|请扮演|可以扮演"
        )
        + who
        + end,
        SKIP,
    )


def examples(r):
    yield from base(r)
    yield from contrast(r)


if __name__ == "__main__":
    run(
        seed=248106,
        steps=7350,
        name=NAME,
        draw=examples,
        count=5450,
        rate=0.00135,
        schema=SCOPED,
        examples=contexts,
        binding=bind,
        sources=("relationship_scope_fit.py",),
    )

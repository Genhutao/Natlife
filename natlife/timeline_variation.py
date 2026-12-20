"""Counterfactual continuations and changes of word order for temporal memory."""

from .timeline import OUTSIDE, UNSPECIFIED
from .timeline_data import PEERS, SLOTS, STRONG, VALUES, Story, day_text

CLAUSES = [
    (
        "吃了{x}",
        "吃的{x}",
        "吃了份{x}",
        "点了一份{x}",
        "吃了碗{x}",
        "吃的是{x}",
        "最后选了{x}",
        "吃了点{x}",
        "吃的其实是{x}",
        "吃的是一份{x}",
        "点了{x}",
        "吃的就是{x}",
        "就吃了{x}",
    ),
    (
        "坐了{x}",
        "搭{x}回家",
        "乘{x}上班",
        "坐{x}出门",
        "坐上了{x}",
        "乘了{x}去上班",
        "坐{x}过桥",
        "出行靠的是{x}",
        "坐{x}上班",
        "乘坐了{x}回家",
        "乘坐{x}上学",
        "乘{x}过江",
    ),
    (
        "去了一次{x}",
        "逛了趟{x}",
        "去过一次{x}",
        "去了趟{x}",
        "去过{x}",
        "走到了{x}",
        "最后去了{x}",
        "最后到了{x}",
        "去的是{x}",
        "去逛了{x}",
        "到过{x}",
        "去了一趟{x}了",
    ),
    (
        "正在{x}",
        "一直在{x}",
        "主要在{x}",
        "做的是{x}",
        "在忙着{x}",
        "都忙着{x}",
        "忙着{x}呢",
        "在{x}来着",
        "忙的事是{x}",
        "在家里{x}",
        "在外面{x}",
        "在练习{x}",
    ),
    (
        "感觉很{x}",
        "感到很{x}",
        "感觉{x}",
        "感到{x}呢",
        "感到非常{x}",
        "真的感到{x}",
        "也感到{x}",
        "当时感到{x}",
        "感到{x}了",
        "心情{x}",
        "心里很{x}",
        "觉得{x}",
        "很{x}",
        "当时特别{x}",
        "有些{x}",
        "情绪很{x}",
        "觉得有点{x}",
    ),
    (
        "读了本《{x}》",
        "看完《{x}》",
        "读完了《{x}》",
        "看的是《{x}》",
        "在读《{x}》",
        "读的是{x}",
        "看了本叫《{x}》的书",
        "看的那本书叫《{x}》",
        "看的书是{x}",
        "读了{x}这本书",
    ),
]
ASK = [
    (
        "吃的是什么",
        "那顿吃的什么",
        "吃了啥来着",
        "吃了什么东西",
        "吃的啥",
        "吃啥了",
        "吃啥",
        "吃了些什么",
        "点的什么菜",
        "吃过什么",
        "吃什么了",
        "那顿饭吃的是啥",
    ),
    (
        "搭什么车",
        "怎么出行的",
        "坐了什么车",
        "是怎么过去的",
        "乘什么车",
        "怎么上班的",
        "怎么出门的",
        "回家坐什么车",
        "怎么去的",
    ),
    (
        "去了哪个地方",
        "去了哪",
        "在哪儿逛的",
        "到过哪里",
        "去的地方叫什么",
        "去哪儿了",
        "去的哪里",
        "去了什么地方",
        "跑哪去了",
        "逛了哪儿",
    ),
    (
        "干了什么",
        "在干啥",
        "主要在忙什么",
        "干嘛来着",
        "做的什么事",
        "都做了啥",
        "在干什么",
        "忙着做什么",
        "做了什么事",
    ),
    (
        "感受如何",
        "是什么心情",
        "感觉怎么样",
        "心情好吗",
        "当时什么感受",
        "情绪怎么样",
        "心情怎样",
        "感觉怎样",
        "心里什么感觉",
    ),
    (
        "在读什么",
        "读的是哪本书",
        "看了哪本书",
        "看的什么书",
        "读的书叫什么",
        "读过哪本书",
        "看的那本书是什么",
    ),
]
PLANS = [
    ("吃{x}", "点{x}", "去吃{x}", "吃点{x}", "尝尝{x}"),
    ("坐{x}", "乘{x}回家", "搭{x}去上班"),
    ("去{x}", "逛逛{x}", "去一趟{x}"),
    ("去{x}", "在家{x}", "练习{x}"),
    ("感到{x}", "觉得{x}", "有点{x}"),
    ("读《{x}》", "看{x}这本书", "读一读《{x}》"),
]
INACTIVE = (
    "正准备",
    "打算",
    "计划",
    "原计划",
    "本来要",
    "想",
    "要不要",
    "只准备",
    "准备",
    "没",
    "没有",
    "根本没",
    "并没有",
    "不想",
    "本打算",
    "本来想",
    "原来想",
    "准备去",
    "想要",
    "可能要",
    "不打算",
)
NAMES = "乔江姜董温许魏石常施洪谢闵黎凌韦蓝秦邱高白吴林月陈郭马薛方张小周刘彭杜孙牛许严黄梁赵于荀"
GIVEN = "欣晴瑶夏悦朝云帆桥明安意语微宏白叶雨华南风良晨光舟喜青松冰诚丽浩平远阳兰暖家燕丹佳言秋歌原凡春岚茶苗玲琴航雅米林桐"


def value_for(rng, domain):
    if rng.random() < 0.45:
        return rng.choice(VALUES[domain])
    return "".join(
        rng.choices(GIVEN + "荷茶包禾汁岛糕饭言堂米雪酒面甜菜汁香师车楼馆文草肉", k=rng.randint(1, 8))
    )


def variation(rng):
    field = rng.randrange(8)
    domain = max(0, field - 2)
    ask = rng.random() < 0.43
    age = (
        rng.choice(
            [0, 1, 2, 24, UNSPECIFIED, OUTSIDE, rng.randrange(32), rng.randrange(32), rng.randrange(32)]
        )
        if ask
        else rng.choice([0, 0, 0, 0, 1, 2, 24, rng.randrange(32)])
    )
    day = day_text(rng, age, ask)
    t = rng.choice(SLOTS[field]) if field < 3 else ""
    peer = ""
    if rng.random() < 0.72:
        peer = (
            rng.choice(PEERS[:-7])
            if rng.random() < 0.26
            else rng.choice(NAMES) + "".join(rng.choices(GIVEN, k=rng.choice([1, 1, 2, 3])))
        )
    with_peer = rng.choice(["跟", "和", "与", "陪", "同"]) + peer if peer else ""
    together = rng.choice(["一起", "一块", "一起", "", "", "一道", "一块儿"]) if peer else ""
    actor = rng.choice(["我", "我", "", "我当时", "那会儿我", "后来我"])
    parts = [actor, day, t, with_peer, together]
    order = rng.choice(
        [
            (0, 1, 2, 3, 4),
            (1, 0, 2, 3, 4),
            (1, 2, 0, 3, 4),
            (1, 0, 3, 4, 2),
            (0, 3, 1, 2, 4),
            (0, 3, 4, 1, 2),
            (3, 4, 1, 2, 0),
            (0, 1, 3, 2, 4),
        ]
    )
    lead = "".join(parts[j] for j in order)
    if ask:
        prefix = rng.choice(
            [
                "",
                "回忆一下",
                "你还记得",
                "我想问",
                "记得",
                "你记不记得",
                "我想知道",
                "帮我想想，",
                "想想",
                "记得吗，",
                "能回忆一下",
                "你能想起来",
                "还想得起来",
                "能不能告诉我",
                "你知道",
            ]
        )
        question = (
            prefix
            + lead
            + rng.choice(ASK[domain])
            + rng.choice(["吗？", "？", "?", "呀", "来着", "呢？", "啊？", "没", "吗", ""])
        )
        return Story(question, field, age, cue=peer, ask=True)
    value = value_for(rng, domain)
    vivid = rng.random() < 0.25
    intro = rng.choice(
        STRONG + ("真难忘，", "我印象很深，", "这是第一次。", "那场争执我始终记得。", "当时特别震撼。")
        if vivid
        else ("", "后来，", "更正一下，", "说错了，", "实际上，", "我记错了，", "对了，", "", "")
    )
    if rng.random() < 0.3:
        future = rng.choice(INACTIVE)
        mod = rng.choice(PLANS[domain]).format(x=value)
        if rng.random() < 0.47:
            lead = actor + day + t + future + with_peer + together
        else:
            lead = lead + future
        body = lead + mod + rng.choice(["。", "，但后来没成。", "。", "，其实没去。", "？", ""])
        return Story(intro + body, field, age, cue=peer, vivid=vivid)
    text = (
        intro
        + lead
        + rng.choice(CLAUSES[domain]).format(x=value)
        + rng.choice(["！", "。", "。", "，挺好的。", "，你记一下。", "。", "。", "呀。", ""])
    )
    return Story(text, field, age, item=value, cue=peer, vivid=vivid)

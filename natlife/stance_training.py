"""Combine independent speaker reports and counterfactual mood/intent lessons."""

from dataclasses import replace
from random import Random

from .dialogue_state import MOODS
from .speaker_data import draw
from .stance import INTENTS
from .stance_lessons import Stance, sample
from .timeline import symbols

KIN = "同学|她|室友|亲戚|他|我哥|朋友|闺蜜|我妈妈|邻居|别人|这位顾客|我家孩子|我的室友|同桌|老师|我们组长|搭档|队友|老周|我朋友|姐姐|搭班的人|我的好朋友".split(
    "|"
)
ROLE = "故事里那个人|漫画里的小孩|小说中的主角|剧本里的同桌|剧里那个人|戏里的我|那位骑士|这部电影里的人|书里的他|游戏里的向导|故事里的小狐狸|虚构的角色".split(
    "|"
)
AFFECT = {
    "anxious": "紧张|心里没底|心慌|害怕|担心|忐忑|着急|焦虑|怕来不及|不安|害怕失败|发愁|怕搞砸|放不下心",
    "angry": "生气|恼火|火大|气愤|愤怒|气得不行|烦躁|心烦|来气|气不过|恼怒|憋着火|愤愤不平|窝火",
    "lonely": "孤单|孤独|寂寞|想找人陪|觉得没人陪|想有人在|想找人说说话|觉得自己被落下了|想有个人陪着|心里空落落的",
    "sad": "想哭|不开心|难过|伤心|消沉|委屈|沮丧|失落|低落|难受|伤感|心里难受|心情不好|郁闷|想掉眼泪",
    "happy": "高兴|开心|激动|兴奋|欢喜|愉快|心情很好|开心得要跳起来|喜出望外|快乐|兴高采烈|满足|乐开了花",
    "relieved": "放松|轻松|放心|安心|释然|松了口气|心情好多了|好多了|踏实|心里舒坦多了|觉得好多了|缓过来了|如释重负",
}
ASK = {
    "advice": "请给我些建议|指点一下我|给我出个主意|你觉得怎么做才好|要怎么回应比较好|你有什么办法吗|给我想想下一步怎么办|怎么开这个口|能帮我想想办法吗|你说该怎么处理|要怎么开口跟对方说才好|如果是你会怎么办|我能做点什么|你给我讲讲可以怎么处理",
    "companion": "想让你陪我待会|你能不能安慰我一下啊|来个拥抱好吗|我想有人陪着我|陪我一会儿好么|你安慰安慰我|现在只想要一点陪伴|我想听你说点安慰我的话|能陪我走一段吗|我想找个人陪我一下|陪我一块儿聊聊|要个抱抱|能不能哄哄我|可以陪陪我么|可以做我的倾诉对象吗|给我一个抱抱就好了|你愿意当我的聊天搭子吗|抱一下就行|我想听点安慰的话",
    "listen": "听听就好|先别支招|你不用想办法|你先听我讲|别急着给我建议|我只想找人听我说几句|我就想说说|不用开导我|先让我把话说完吧|让我讲给你听|别分析原因|只要听我倒点苦水就行|你安静听就好了|请你先听一下我的感受|等一下再说怎么做|我不需要你给解决方案|能不能听我吐槽一会儿|陪我听听就好，不要讲道理",
    "silence": "先别说话|不用回复|我想静静|不要回应了|先别来打扰我|让我自己待一会|先让我安静|不要再讲了|不用再发了|先暂停一下|暂时不要回我|别回我的消息|你什么都不用说|我说完之前别讲话",
    "deny": "你弄错了|才不是你说的那样|没这个意思|你猜反了|你说的不是我的感受|我没有那么想|我没那么说|别误会我|你不要给我下定义|这话我没说过|你有点冤枉我了",
    "self_feel": "你自己有没有感觉|你也会有这种心情吗|你自己的心情呢|你心里有情绪吗|你也会有难过的时候吗|你真的能体会情绪吗|说说你的感情吧|你会有自己的想法吗|你心里是怎么感受的",
}


def choose(rng, options):
    return rng.choice(options.split("|"))


def social(rng: Random):
    roll = rng.random()
    c = rng.choice
    a, b = rng.sample(MOODS[1:], 2)
    active = choose(rng, AFFECT[a])
    other = choose(rng, AFFECT[b])
    i = choose(rng, "我|我自己|我现在|我其实|我最近|说实在的我|本人|说真的我|我今天|我真的|和他不同我")
    peer = c(KIN)
    if roll < 0.16:
        prefix = choose(
            rng,
            "我没说我|我可没说过我|谁说我|我哪里|别以为我|你误会了，我并不|我并没有|我一点都没有|别说我|我啥时候说过我|我哪里说我|我哪有|我又没有|别瞎猜，我没|我不是|我没讲我|你以为我|你说我|我根本就没|我才没|我没说自己|我没有说我很|不对，我并不|我并不觉得自己",
        )
        return Stance(
            prefix
            + active
            + choose(
                rng, "|||啊|吧？|呢？|，你理解反了|，你误解我了|呀|的意思|的事。|这回事啊|，别再这么说了"
            ),
            "neutral",
            "deny",
            "unknown",
        )
    if roll < 0.52:
        pos = (
            i
            + choose(rng, "|有点|有些|挺|特别|感到|比较|非常|真的很|更像是|就是|反而|只是|倒是|也有点")
            + active
        )
        neg = (
            choose(
                rng,
                "可我不|我不是|根本没有|不是|倒不是|我没那么|我不觉得|也没觉得|我才没|没说我|我还没到|我并非|并没有",
            )
            + other
        )
        prior = (
            choose(rng, "刚才我很|之前有点|我昨天还|原本我挺|上礼拜我|起初我很|以前我也|我以前会")
            + other
        )
        quote = (
            peer
            + choose(rng, "说他|最近|昨天挺|很|一直说她|告诉我她好|可能|担心我|总以为我很|说自己")
            + other
        )
        ask = rng.choice(("plain",) * 6 + ("listen", "companion", "advice", "silence"))
        left = c((prior, neg, quote, quote))
        text = c(
            (
                left + "，但现在" + pos,
                pos + "，" + neg,
                neg + "，" + pos,
                quote + "。" + pos,
                prior + "。现在" + pos,
                pos + "。" + peer + "才" + other,
                pos + "，" + choose(rng, "没有|没到|哪里至于|谈不上") + other + "的程度",
            )
        )
        if ask != "plain":
            text += "。" + choose(rng, ASK[ask])
        return Stance(text, a, ask, "self")
    if roll < 0.72:
        owner = c(("fiction", "other", "other"))
        whom = peer if owner == "other" else c(ROLE)
        feeling = c(
            (
                whom + choose(rng, "觉得|有点|好像|很|有些|好|说他|今天|似乎很|看上去") + active,
                whom + choose(rng, "说：“我很|跟我讲，我好|说自己有点") + active + "。",
            )
        )
        ask = c(("plain", "plain", "advice", "listen"))
        if ask != "plain":
            feeling += "，" + choose(rng, ASK[ask])
        return Stance(feeling, "neutral", ask, owner)
    if roll < 0.82:
        return Stance(
            choose(
                rng,
                "你会|你会不会|那你|你自己|你心里|你也会觉得|你有没有|你真的|你有时候会|我想知道你会不会|你也有|你难道也会",
            )
            + active
            + choose(rng, "吗|么|过吗|的时候吗|吗？|的感觉吗|不|嘛|吗喵|呢|吗，告诉我吧"),
            "neutral",
            "self_feel",
            "unknown",
        )
    want = c(tuple(ASK))
    return Stance(
        choose(
            rng,
            "|||能不能|好吧，|不用担心，|这一次|你就|今天|我想说，|你可以|算了，|现在的话，|我知道了，",
        )
        + choose(rng, ASK[want]),
        "neutral",
        want,
        "unknown",
    )


def draw_one(rng):
    roll = rng.random()
    if roll < 0.33:
        return sample(rng)
    if roll < 0.60:
        return social(rng)
    if roll < 0.69:
        from .discourse_data import scene

        x = scene(rng)
        return Stance(x.text, "neutral", "plain", "unknown")
    if roll < 0.75:
        from .fact_variation import varied

        a = varied(rng)
        return Stance(rng.choice(a.turns + (a.question,)), "neutral", "plain", "unknown")
    text, label, *_ = draw(rng)
    return Stance(
        text,
        label if label in MOODS else "neutral",
        label if label in INTENTS else "plain",
        "self" if label in MOODS else "unknown",
    )


def lesson(rng):
    while True:
        x = draw_one(rng)
        if rng.random() < 0.43:
            x = replace(
                x,
                text=rng.choice(
                    (
                        "",
                        "哎，",
                        "嘿，",
                        "刚才，",
                        "嗯，",
                        "其实，",
                        "那",
                        "所以，",
                        "我跟你说，",
                        "这件事，",
                        "好吧，",
                        "可是，",
                        "哎呀，",
                        "等等，",
                        "好啦，",
                        "我想说的是，",
                        "也许，",
                        "其实吧，",
                        "你好，",
                        "喵，",
                    )
                )
                + x.text
                + rng.choice(
                    ("", "呀", "啊", "…", "嘛", "呢", "！", "哈", "。", "？", "吧", "喵", "的")
                ),
            )
        if 0 < sum(1 for _ in symbols(x.text)) <= 94:
            return x

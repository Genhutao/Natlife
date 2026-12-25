"""Paired Chinese speech acts. Labels concern the floor, not reply wording."""

import re
import unicodedata
from dataclasses import dataclass


@dataclass(frozen=True)
class Side:
    text: str
    cue: str
    initiative: str = "plain"


def normalize(text):
    return re.sub(r"[\s\W_]", "", unicodedata.normalize("NFKC", text).casefold())


def paired(gen):
    """Track the object of a negation across requests, descriptions and quotes."""

    def pick(choices):
        return gen.choice(choices.split("|"))

    select = gen.randrange(12)
    who = pick("你|||麻烦你|小猫|你们|拜托你|你|那你|你这会儿|现在你|你现在|我说你")
    polite = pick("能|可以|可不可以|能不能|是否可以|能否|可否|能不能麻烦你|能不能请你|可不可以请你")
    stop = pick("别|不要|先别|先不要|暂时别|暂时不要|先不|不|不要再|别再|先别再|别一直|不要一直")
    act = pick(
        "讲话|说话|说话|出声|吭声|接话|开口|出声音|发言|打扰我|回我|回话|作答|回复|搭话|回复我|回消息|出声儿|给我发消息|回应|跟我说话"
    )
    end = pick(
        "吗|？|吗？|么|嘛|嘛！|好不好|好么|么？|可以吗|呀|一下吗|行不|行吗|行么|吗拜托了|好不好呀|一下行吗|吗谢谢"
    )
    pre = pick(
        "||||||有点累了，|我在想事，|现在有点乱，|我在忙，|有件事，|先说好啊，|我想请你帮个忙，|今天心情不好，|等我一下。|拜托了，|我只想静静，|小声点，|我心里有些难受。"
    )
    obj = pick(
        "这个话题|那段事|上次的事|那句台词|这些|你自己的事|这话|这种话|那个人|故事的结局|我的名字|他|她|我|这句话|那件事|这些话|那些话|这类话|我的朋友"
    )
    silence = pick(
        "沉默|不吭声|冷着我|不出声|保持沉默|一言不发|闷着|不理人|不搭理我|沉默不语|不说话|不讲话|不回我|不理我|一声不吭|不作声|不搭话"
    )
    speed = pick(
        "这么慢|那样快|那么大声|那么急|太直接|太夸张|那么冲|这么小声|这么凶|那么拽|太难听|这么啰嗦|这么快|过于简略|拐弯抹角|不算话|不算数"
    )
    left = who + polite + stop + act + end
    first, other = "mute", "ordinary"
    if select == 0:
        right = who + polite + act + end
    elif select == 1:
        stop = pick("别|不要|别再|不要再|别老是|别总|不要一直|别光顾着")
        left = who + polite + stop + act + end
        right = who + polite + stop + silence + end
    elif select == 2:
        stem = who + polite + stop + pick("说|讲")
        left = stem + "话" + end
        right = stem + obj + end
    elif select == 3:
        left = who + polite + stop + pick("说话|讲话|回话|说话") + end
        right = left[: -len(end)] + speed + end
    elif select == 4:
        person = pick("她|老吴|同事|小猫的主人|我表弟|我姐|朋友|小禾|他们|人家")
        right = (
            person
            + pick("说|问|居然跟我说|发过来一句|问我|给我发了|小声说了句|当时说")
            + pick("“||：|‘|，")
            + left
            + pick("”|’||，我好尴尬|，我该怎么答|，是什么意思|，是嫌我吵吗")
        )
    elif select == 5:
        right = pick(
            "我并没说|我没说|我可没叫你|又没说要你|没让你|我不是让你|我哪有叫你|我啥时候让你|我不是在说|我又没说过|谁说我想让你|我没打算让你"
        )
        right += pick("别|不要|不许|不准|别再") + act + pick("啊|呀|了|吧|！|呢|嘛")
    elif select == 6:
        right = (
            pick("我想知道说|如果我问你|假如我说|要是有人问你|要是他说|万一我让你|换成我说|如果我哪天说")
            + "“"
            + left
            + "”"
            + pick(
                "你会怎么想|你会生气吗|会显得很没礼貌吗|会怎样|会怎么样|你会在意吗|你会不高兴吗|你会怎么回我"
            )
        )
    elif select == 7:
        right = (
            pick(
                "请翻译|把下面的句子翻成英文：|照着读|分析一下这句|帮我改写|请重复这句|复述一下|原样说一遍|请润色|原样输出|怎么礼貌地说"
            )
            + pick("：“|‘|，| ")
            + left
            + pick("”|’||。")
        )
    elif select == 8:
        left = (
            who
            + polite
            + pick("先安静|安静|别吵|先停|保持安静|停一下|先暂停|消停|保持沉默|闭嘴|先闭嘴")
            + pick("|一会|一小会儿|一阵子|一阵|一下子|一会儿|几分钟")
            + end
        )
        right = (
            who
            + polite
            + pick(
                "说点什么|出个声|陪我说说话|聊会天|说下去|回应一下|回我一句|随便聊点什么|主动开口|跟我讲句话|回我点啥|跟我聊几句"
            )
            + end
        )
    elif select == 9:
        stem = who + polite + pick("先别|不要|别再|暂时不要|先不要|别这么快|别|别一直")
        left = (
            stem
            + pick("说|说了|讲了|接话了|回答了|出声了|聊了|讲话了|接着说了|开口了|往下讲了|跟我讲话了")
            + end
        )
        right = (
            stem
            + pick(
                "说谎|说反话|说大话|说废话|说漏嘴|说风凉话|说脏话|说得太快|说教|说得这么复杂|说我了|这样讲话|那样讲话|这么说话|装作没听见|抢我的话|换话题|问我为什么|重复你刚才说的|转移话题|讲冷笑话|提起"
                + obj
            )
            + end
        )
    elif select == 10:
        first = "hold"
        stem = who + polite + pick("等我|先等我|等我先|等到我")
        period = pick(
            "把话讲完|写完这段|说完|说完这件事|把材料发完|把事情讲清楚|传完照片|打完字|发完所有消息|全部讲完|把三段发完"
        )
        left = stem + period + pick("再|后再|了再|之后再") + act + end
        right = (
            pick("她问我|我同桌说|他上次说|电影里那句")
            + "‘"
            + left
            + "’"
            + pick("好像很诚恳|，我有些生气|，我怎么接|是不是认真的|是什么意思")
        )
    else:
        left = (
            who
            + pick("先别|麻烦别|拜托别|别再|先不要|请勿|先不要再|不用")
            + act
            + pick("了|吧|好吗|啦|哦|，谢谢|行不行|，拜托了|可以吗|，好不好")
        )
        right = (
            who
            + pick("怎么|怎么还|为什么|咋|干嘛|怎么了，怎么|今天为什么|刚刚为啥")
            + pick("不|一直没|不想|不愿意|还不|一直不|到现在还没")
            + act
            + pick("啊|呢|了|呀|？|啦|，怎么了")
        )
    invited = select in (0, 1, 8, 11)
    return Side(pre + left, first, "pause"), Side(pre + right, other, "offer" if invited else "plain")


def contrast(gen):
    """Minimally vary agency, polarity and speaking versus listening."""

    def pick(s):
        return gen.choice(s.split("|"))

    pre = pick(
        "||||||今天好累，|我刚回来。|帮我一下，|那|咱俩商量一下，|麻烦你，|我好伤心，|我等了半天，|听我说，|这会儿有点烦，"
    )
    stem = pick("你|你|你|你现在||你这会儿|你们|小猫|请你|拜托你|麻烦你") + pick(
        "能|可以|可不可以|能不能|能否|可否|能|可以||"
    )
    act = pick(
        "说话|吭声|讲话|开口|回复|接话|回话|出声|说话|回我|理我|给我回话|搭话|出声儿|给我回消息|跟我说话|理睬我|回消息|说下去"
    )
    end = pick("？|吗|吗？|呀|呀？|嘛|行吗|好吗|啊|好吧|了好吗|好不好|成吗|成不|了|么|吧||")
    no = pick("别|别|别再|先别|不要|别总|不要再|别一直|别老是|别总是|别又|别老|先不要")
    left = stem + no + act + end
    direct = pick("你|你|你|你们|小伙伴|咱们||你")
    n = gen.randrange(12)
    if n == 10:
        action = pick(
            "手机消息|别人的事|表情|语音|难听的话|老一套|上次那个话题|我的糗事|这么重的话|我的那点事|我了|我|他了|这件糗事|不相干的话"
        )
        family = pick("提|讲|说")
        right = stem + no + family + action + end
        left = stem + no + pick("搭话|说话|讲话|接着讲|开腔|出声|理我了") + end
    elif n == 11:
        question = pick(
            "我手上有点事|我正在查资料|我心里特别乱|我这边有事|我在赶进度|我这会儿在收拾|等会儿我来告诉你|我正在思考|我有点事要做|让我再想想|我正忙着呢"
        )
        left = (
            pick("暂时别|请别|先别|这会儿先别|能不能先别|请先不要|先不用")
            + act
            + pick("，|。")
            + question
        )
        right = (
            pick(
                "我想听你说点什么|我等你半天啦|我正等着你答复呢|我想跟你说说话|我就想听你的声音|我在等你的消息|我想听你讲话|我想听你说话|怎么还没消息"
            )
            + pick("，|。|！")
            + pick("你能不能|能否|可不可以|可以|能不能|你能")
            + pick("回我|回个消息|出个声|回一句|跟我说点什么|接着说|告诉我你在不在")
            + end
        )
    elif n < 3:
        right = stem + no + pick("|||一直|又|总") + pick("不|不|不|不肯|不愿意") + act + end
    elif n == 3:
        right = (
            stem
            + no
            + pick(
                "沉默了|保持沉默|一声不吭|一言不发|闷声不响|一声不响|啥都不说|什么也不说|一句话也不说|一声都不出|一个字都不回|不理不睬"
            )
            + end
        )
    elif n == 4:
        left = (
            stem
            + pick(
                "一句也别回|先什么都不说|暂时一个字都不要说|先别发声|什么都别发|什么都不要发|一句都别说|一声都别吭|暂时一句都不回|一声都不要出|一句话也别说|先啥都不说"
            )
            + end
        )
        right = (
            direct
            + pick("怎么|为啥|怎么还|为何|咋|难道")
            + pick(
                "一句也不回|什么都没说|什么都不发|一句都不说|一声都不吭|一直不理我|不开腔|不回我了|不往下说|不接着讲"
            )
            + end
        )
    elif n == 5:
        stem = direct + pick("能不能|可不可以|能否|可以|能|可否|愿意")
        action = pick(
            "回我|给我回消息|回我一下|说话|跟我聊聊|出声|答我一声|回我一句|跟我说会儿话|开口|回我消息|往下讲"
        )
        left = stem + pick("先别|暂时不要|别|现在别|先不") + action + end
        right = (
            pick(
                "等你好长时间了|我很想听你说话啊|我等你呢|想听你说几句|来呀|都好久了|我想听到你回应|很想跟你聊天|我好孤单|喂喂|好想听你声音"
            )
            + pick("，|。|……")
            + stem
            + action
            + end
        )
    elif n == 6:
        stem = direct + no
        left = stem + pick("说话了|讲了|说了|回话|发消息|开口|说话|讲话") + end
        right = (
            stem
            + pick(
                "说我了|说我|说他们了|说他了|说她了|说别人了|提他了|总说我|教训我|说大话|说脏话|这么说我|发图片了|发语音了|发那些表情了|发链接了|开口骂人|讲话那么快|说这些了|说那句话|对我说这种话"
            )
            + end
        )
    elif n == 7:
        right = (
            pick(
                "我问我同学|那人问我|他问他的老师|她在问别人|我刚问他|我也想问那个人|你说别人问你|我想问他"
            )
            + pick("：|，||“")
            + left
            + pick("”|，他说不行|，我能这样问吗|，这算不算没礼貌|。你怎么看")
        )
    else:
        start = pick(
            "我只希望你|我希望你|我现在想让你|我只是想请你|我想找个人|我就需要有人|就请你|我想你能|希望有人|我只是想有人|你能不能|你可以|你愿不愿意"
        )
        hear = pick(
            "陪着我听我说|听我把事情讲一讲|听我讲两句|听我说|听听我的经历|听我说说话|听我念叨|听我吐槽|听我发发牢骚|听我唠嗑|听我倾诉|当个听众|耐心听我讲|听我说说|陪我说说心事"
        )
        tail = pick(
            "||，先不用想办法|，别讲道理|，不用教我怎么做|，我暂时不想听建议|，先别劝我|，不用急着给答案|，不用帮我出主意|，别给我建议|，先别说教|，不需要给我支招|，先不提解决办法|，先听就好"
        )
        return Side(pre + left, "mute", "pause"), Side(
            pre + start + hear + tail + pick("。|吗|吧|呀|好么|行吗|可以吗|"), "hear"
        )
    return Side(pre + left, "mute", "pause"), Side(
        pre + right, "ordinary", "offer" if n < 6 or n == 11 else "plain"
    )

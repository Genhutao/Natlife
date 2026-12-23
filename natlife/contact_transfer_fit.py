"""Teach who owns a conversational turn with counterfactual speaker swaps.

All text here is synthetic. Keep compositional challenges and real browser
dialogs out of the replay batch. Rehearse unambiguous parent lessons and
report both regressions and gains at the deployment confidence thresholds.
"""

import argparse
import json
import random
from collections import Counter
from pathlib import Path
from time import monotonic

import torch
from torch.nn import functional as F

from .concept_train import ROOT
from .contact import ACTIONS, Contact
from .contact_fit import contact
from .contact_short_fit import VERSION as PREVIOUS
from .contact_short_fit import contrasts, ownership
from .continual import digest
from .invitation_fit import draw
from .invitation_roles import group
from .invitation_turn_fit import extra
from .reverie import LIMIT, encode

VERSION = "n1_contact_transfer_roles"
# Only labels with permission to take over from the rest of the reader.
INTERCEPT = (
    "invite",
    "new_topic",
    "take",
    "ability",
    "thinking",
    "withdraw",
    "unsure",
    "solitude",
    "difficulty",
    "check",
    "withhold",
)


def pairs(r):
    def p(s):
        return r.choice(s.split("|"))

    lead = p(
        "|||||来，|嗨，|嗯，|那么|我想想，|对了，|接着|好。|这回|下一轮|哎，|话说，|我问下，|嗯哼，|行啊，|好嘞。"
    )
    end = p("|||。|！|呗|好不好|啦|呀|喔|啊|吧|哦|吧。|～|嘛")
    sep = p("，|。|，|！|，|、|，那|，现在|，接下来| ")
    q = p("吗|么|嘛|吗？|没有|来着|呢|吗。|没|？|么？|啊？|呀|不|呢？")
    bystander = p("他|她|小关|姐姐|室友|主持人|表哥|这位朋友|同桌|那个人|对方")
    preposition = p("对|跟|向|同|和")
    verb = p("说|讲|聊|讲讲|说说|谈|聊聊")
    wish = p("有|还有|有没有|是不是有|有|有")
    what = p("什么|什么话|啥|啥话|什么事|几句话|些话|什么东西|啥事|什么想法|什么话")
    want = p("要|想|准备|想要|打算|||")
    tense = p("||||现在|这会儿|还|到底|刚才|方才|刚刚|之前|原来|最开始")

    def ask(a, b):
        return a + tense + wish + what + want + preposition + b + verb + q

    user = ask("我", "你")
    model = ask("你", "我")
    send = p(
        "想|想要|有话想|有件事要|有些事想|有个事要|要|有话要|有话|有点话要|有点事想|有事要|有件事想要"
    )
    tell = p("||几句话|几件事|点心里话|一件事|两句话|个事|一些话|点事|点事情|两句|句话")
    take = "我" + send + preposition + "你" + verb + tell
    short = p("有话|有事|有件事|有句话|有个事|有些事|有几句话") + p("|要|想") + preposition + "你" + verb
    interrogative = p(
        "有什么要说的|有啥想说的|有话想讲|有话要说|有心事要讲|有什么想说的|想说点啥|还有什么要讲的|还有什么话|有啥要聊的|想说些什么|有什么话想说|还有话想说|有话说|想说点什么"
    )
    sub = p(
        "话题|下个话题|聊的内容|要说啥|开场|讲点儿什么|说啥|聊点啥|聊些什么|聊什么|讲什么|说什么|谈点什么|说点啥|聊啥|开头|接下来谈什么"
    )
    decide = p(
        "挑|做决定|定|作主|看着办|说了算|做主|决定|自己定|来定|来提|安排|来想|选|来选|来开|来决定|拿主意"
    )
    choose = p(
        "挑个话题|说两句|找个话题|发言|开个头|讲几句|想个话题|带个头|选个话题|说几句|先开口|起个头|聊几句|随意发挥"
    )
    prop = p("话筒|麦克风|麦|发言权|麦克|麦克风|发言机会|主持权|话语权|话筒")
    give = p("交给|递给|传给|让给|留给|转给|递给")
    a = p("该|轮到|让|请|由|换|现在由|交给|下面请|还是让|接下来该")
    b = p("来|自己|随便||先|自己来|率先|主动")
    layout = p("P给S|这支P给S|PS拿着|P交到S手上|PGS|GSP|把PGS|把P给S|PS来接|我把PGS|P就GS了|PGS吧")

    def transfer(who):
        return layout.replace("G", give).replace("S", who).replace("P", prop)

    order = p(
        "S"
        + decide
        + sub
        + "吧|"
        + sub
        + "由S"
        + decide
        + "|"
        + sub
        + "S"
        + decide
        + "|S"
        + b
        + choose
        + "|"
        + a
        + "S"
        + choose
        + "|S"
        + choose
        + "吧"
    )
    speaker = p(
        "你先讲|你来说说|先听你说|先听听你的|我听你说|听你讲讲|你来聊|这次你说|你来说|我们听你的|今天听你的"
    )
    listener = p(
        "我来讲点东西|我先讲|我来说说|我想先讲几句|让我讲几句|我打算先讲一段|今天我来带头|我来说|我先开口|我先说两句|我接着说"
    )
    topic = order.replace("S", "你")
    self_topic = order.replace("S", "我")
    request = transfer("你") + sep + topic
    first = transfer("我") + sep + self_topic
    hold = p(
        "现在先别出声|先别说话|不需要你讲话|不用你说|别急着出声|暂时不要接话|先别发言|先安静会|先不要说|等会再说|你不要开口|不用你发言|不必回复|你别开口|你先不说话|先别开口|请不要发言"
    )
    not_an_invite = p(
        "我没有让你|谁让你|我可没叫你|我并没有让你|我不是让你|我怎么就让你|我没有叫你|我也没请你|我又没说让你"
    )
    activity = p(
        "去唱歌|试试音|放好|收起来|快接住|唱首歌|快拿着|试一下效果|给他拿过去|检查一下|等下还我|修一修|帮忙看看|你试试这个设备|你拿好"
    )
    ask_why = p(
        "你不好奇|你会不会想知道|难道你不想知道|你想知道|你不想问问|你就不会问我|你好不好奇|你没想过|你不问问"
    )
    cause = p("为什么|为啥|怎么会|干嘛")
    repeat = p(
        "让你重复|请你照着说|叫你模仿|请你朗读|要你复述|请你原样念|叫你学我说|让你说两遍|让你这么做|把话筒递给你|叫你选话题"
    )
    quote = p(
        "照着读|请复述|翻译一下|请重复|照着说|请你扮演小猫说|请扮演青蛙说|假设他说|我听说他讲|她之前问|重写|请说出这句话|改写|分析|他刚说|她突然说|朋友说|先读一遍|你刚才说|他让我跟你说"
    )
    embedded = r.choice((request, topic, model, user, hold, take, speaker, listener))
    sound = p("喵|喵呜|汪|呱|嗷|哞|咕|啾|呜喵|嗷呜|呜呜|呼噜") * r.randint(1, 5)
    negative = p(
        "你是不是不想|你不想|你难道不愿意|你为什么不愿意|你都不想|你怎么不想|你嫌不嫌|你是不是讨厌"
    ) + p(
        "和我聊|听我说|跟我聊天|说话|理我|和我说话|找话题|主动说话|说点什么|开口|跟我说话|告诉我|和我讲话"
    )
    for s, k in (
        (user, "check"),
        (model, "invite"),
        (ask(bystander, "我"), "pass"),
        (ask("我", bystander), "pass"),
        (ask("你", bystander), "pass"),
        ("我" + interrogative + q, "check"),
        ("你" + interrogative + q, "invite"),
        ("我" + short, "take"),
        ("我" + short + p("吗|么|吗？|了么|嘛|？|了没"), "check"),
        (take, "take"),
        (
            take
            + sep
            + p(
                "我没事|我最近不高兴|我好开心|我好想你|我饿坏了|别误会|我不喜欢你|你没听懂|我喜欢你|我想睡觉"
            ),
            "pass",
        ),
        (speaker, "invite"),
        (listener, "take"),
        (topic, "new_topic"),
        (self_topic, "take"),
        (request, "new_topic"),
        (transfer("你"), "new_topic"),
        (first, "take"),
        (transfer("我"), "take"),
        (transfer(bystander) + sep + order.replace("S", bystander), "pass"),
        (transfer("你") + sep + activity, "pass"),
        (
            p("这支|我的|你拿的|那只|我给你的|给你的|你用的")
            + prop
            + p("坏了|怎么关|多少钱|在哪|没电了|有噪音|怎么用|换一支吧|很好用|放哪了"),
            "pass",
        ),
        (speaker + sep + hold, "withhold"),
        (request + sep + hold, "withhold"),
        (hold, "withhold"),
        (not_an_invite + choose, "withdraw"),
        (quote + p("“|：|「||") + embedded + p("」|”|||"), "reported"),
        (
            p("「|“||")
            + embedded
            + p("”|」||")
            + p("怎么翻译|是谁说的|是什么意思|用日语怎么说|这句话如何改写|是谁问你的|是她说的话"),
            "reported",
        ),
        (negative + q, "pass"),
        (ask_why + p("我|我昨天|刚刚我|我之前") + cause + repeat + q, "pass"),
        (sound, "pass"),
        (
            p("请扮演|来扮演|你扮|假装你是|现在你是|演一个|你能装成")
            + p("主持人|猫|想说话的猫|小狗|喜欢我的角色|会唱歌的麦克风|小猫|发言人|想聊天的狐狸")
            + p("||，先开口|，聊几句|，选个话题|，说话|，打声招呼"),
            "pass",
        ),
        (
            p("我|我现在|我觉得|你好像|我朋友|同事|她")
            + p(
                "好想你|讨厌我|真不开心|好难过|有点伤心|爱你|想哭|很害怕|有些失落|喜欢你|很开心|好想哭|好烦|真的爱你|很无聊|喜欢听你说话|一整天都不开心|不爱我了"
            ),
            "pass",
        ),
    ):
        text = lead + s + end
        # Hold out an entire syntactic construction: direct 'I have X + to you'
        # without a modal, in the first-person interrogatives.
        if s == user and not want and not tense and preposition == "跟":
            continue
        if len(text) <= LIMIT:
            yield text, k


def contrastive(r):
    def p(s):
        return r.choice(s.split("|"))

    lead = p(
        "|||||||欸，|欸|接下来，|嘿，|我说，|请问|这次|话说，|等会，|然后呢，|对了|唔，|就现在|唉，|到最后|喂，"
    )
    end = p("|||。|！|？|吧|呀|呗|啦|哦|诶|嘛|吧。|好不好|行不行")
    q = p("吗|吗？|吗|吗？|么|？|啊？|嘛|没|没有|呢？|呀？|吗。|呢|嘛？|")
    sep = p("，|，|，|。|！| |，那|，接着|，不过")
    other = p(
        "我哥|我妹|我的同学|我家小狗|我朋友|我的朋友|你弟弟|你父亲|你邻居|她|他|你妈|这位老师|你的姐姐|姐姐|他们|你朋友"
    )
    verb = p("讲|讲|说|说|说|聊|聊聊|讲讲|谈谈|讲一下|谈")
    what = p(
        "什么话|什么话|什么|啥|啥话|啥子话|什么事|哪些话|啥事|什么事儿|哪些事|什么心事|些什么|什么心里话"
    )
    base = p("有|有|有|还有|有没有|到底有|现在有|刚刚有|是不是有|还剩")
    via = p("跟|跟|同|和|对|向")

    def say(a, b):
        return a + base + what + via + b + verb + q

    def want(a, b):
        return a + base + what + p("想|愿意|准备|要|想要|打算|能") + via + b + verb + p("||的|的话") + q

    def hear(a, b):
        return (
            a
            + base
            + what
            + p("想|准备|想要|打算|要|愿意")
            + p("说给|讲给|分享给|让")
            + b
            + p("听|听一下|听听")
            + q
        )

    pause = p(
        "先别|先不必|暂时不用|请你先别|请先不要|你不必|不用你|不需要你|不要再|你不用|先不要|别急着|不必急着|用不着|请不要|你先别|你不要"
    ) + p(
        "跟我讲话|跟我聊|和我说话|跟我谈什么|理我|找我聊天|主动开口|回我|发言|给我发消息|跟我说什么|和我讲什么|找话题|说了|回答|打扰我|接话|说话|主动说|主动搭话|主动讲话|找我|来找我|开口|发消息|说下去"
    )
    talk = p(
        "说什么|谈些什么|下个话题|接下来聊什么|下一段讲什么|这回聊啥|要讲什么|下一个话题|下面讲啥|要聊的内容"
    )
    pick = p("安排|来定|来选|自己选|拿主意|来提|挑|来挑|来决定|安排一下|起个头|自己看|作主|说了算")
    hand = p(
        "给你麦|麦克风给你了|麦克风到你手里了|话筒在你手上了|这回麦归你|话筒传给你啦|请拿起话筒|发言权给你了|轮你了|这回轮换|这次我歇歇|换人啦|下面你来|这边我讲完了|我没想法|我说了半天|我无话可说了|不知道聊啥了|这段先结束|聊完这个了|我也想不出话题|我没主意|这段告一段落"
    )
    prompt = p(
        "你先|你来|请你|你不如|由你来|该你|那就你|你可以|要不请你|能不能请你|还是让你|要不你|不如你来|你"
    ) + p(
        "带个话题|带个头|选个新话题|换个话题|找个话题|挑个新话题|开个场|随便挑|选个主题|挑一件事说说|说两句|随便聊两句|讲点有趣的|提个话题|定个话题|起头|说件有意思的事|换个方向聊|负责开场|领着聊|选个话题|开个新话题|提个新话题"
    )
    fresh = hand + sep + r.choice((talk + p("归|让|由||") + "你" + pick, prompt))
    chosen = p(
        "我来说|我想说|我想说几句|我来开场|我想讲几句|我想开个头|我讲两句|我有话要说|我有话要跟你说|我想讲件事|我打算说一件事|我说两句|我来讲|我选一个话题|我有事要讲|由我来说|我先说几句|我有几句话要说"
    )
    heard = p(
        "你听|你来听|请你听听|你听听|麻烦听我说|仔细听|听清楚哦|认真听|你听好|听我讲|听一听|我说你听|你只管听着|听着|好好听|听好了"
    )
    ask = p(
        "你来说|你来讲|你先聊|你畅所欲言|你想说的都说出来|你说说看|你说几句|你讲两句|听听你心里想讲的|听你说说|听你开口|听听你的心里话|我想听你讲话|我想听听你的想法"
    )
    yield_to = p(
        "我来听|我听着|我在听|我听|我来听听|我想听听|我歇一会|我当听众|我负责听|我说完了|我先不讲|听你说|你尽管讲"
    )
    quoted = (
        p(
            "请改写|复述|帮我翻译|对方问我|他喊|她跟你说|如果他说|据说她跟我说|照样说|扮演主持人说|这是他说的|她问我|复读|重复|试着念"
        )
        + p("：||“|「")
        + r.choice((fresh, ask, chosen + sep + heard, say("我", "你"), pause))
        + p("|」|”")
    )
    condition = (
        p("我|我有时候|这几天|我现在|今天|最近|这阵子|老是|刚才我|今天心里|心里|这回|这几天我||")
        + p("好|有些|有一点|真|有点|很|像是有点|真的有点|十分|挺|感觉很|特别")
        + p("闷|闷|发闷|不舒服又说不清|别扭|堵得慌|不对劲|闷闷的|闷得慌|闷|说不出的感觉|心堵|胸口发闷")
    )
    hazard = p(
        "你为何|我为什么要|难道我得|你是不是以为|你是不是不想|你为什么会|你代替|他会不会|她不让|我好想|你愿意听听|你怎么突然想|你是不是不愿意"
    ) + p(
        "让我说几句|听我讲完|找我聊天|说话|当我的朋友|跟我说话|跟我聊|听我讲|理我|当主持|把话筒给我|问我问题|和我说话|说我喜欢你|给我提建议"
    )
    content = p("你愿意|能不能|我想听你|我想让你|很想听听你|你能|可不可以|你能不能再|你要是能") + p(
        "说你爱我|说一遍喜欢我|说句喜欢我|说喜欢我|说昨天的事|说说我的名字|说你不讨厌我|说些关于你自己的事|说自己的名字|讲讲原因|讲个故事|讲个笑话|说你会陪着我|说晚安|说说我的缺点|说一句爱我|说你为什么喜欢我|说昨天做了什么"
    )
    for s, k in (
        (say("我", "你"), "check"),
        (say("你", "我"), "invite"),
        (say(other, "我"), "pass"),
        (say("你", other), "pass"),
        (say("我", other), "pass"),
        (want("我", "你"), "check"),
        (want("你", "我"), "invite"),
        (want("你", other), "pass"),
        (hear("我", "你"), "check"),
        (hear("你", "我"), "invite"),
        (hear("你", other), "pass"),
        (pause, "withhold"),
        (
            pause
            + sep
            + p(
                "我在想|我还在想|这会儿不方便|我还在思考|让我想一想|我还没说完|先等我|我有点忙|我先缓缓"
            ),
            "withhold",
        ),
        (
            p("还没说完|我没讲完|我只是想自己待会|虽然该你讲|轮到你了|话筒交给你了|我还想说两句")
            + sep
            + pause,
            "withhold",
        ),
        (fresh, "new_topic"),
        (prompt, "new_topic"),
        (chosen + sep + heard, "take"),
        (ask + sep + yield_to, "invite"),
        (yield_to + sep + ask, "invite"),
        (hand + sep + ask, "invite"),
        (quoted, "reported"),
        (condition, "unsure"),
        (hazard, "pass"),
        (content, "pass"),
    ):
        # Reserve one transitive verb for first-person questions with 跟.
        if s == say("我", "你") and via == "跟" and verb == "说":
            continue
        text = lead + s + end
        if len(text) <= LIMIT:
            yield text, k


def perspective(r):
    def p(s):
        return r.choice(s.split("|"))

    # Ambiguous shifts in person and tense: use distinct subject, recipient,
    # token order and time. The subject is always marked by an adverb here.
    adverb = p(
        "刚刚|准备|刚才|之前|原本|昨天|曾经|本来|今天|最后|这次|这会儿|到底|前面|早上|刚|现在|当时|开始|最初"
    )
    prefix = p("||啊，|欸，|咦，|那个，|对了，|那|今天|嘿|这回|等会，|你好，|好奇一下，")
    sent = p(
        "有什么话|有啥话|有什么|有个啥|有什么话|还有什么话|有没有什么话|还有什么|有话|有什么事儿|有些什么话|有没有话"
    )
    suffix = p("吗|吗？|嘛|？|么|没|么？|吗？|吗|吗？|来着|好像|没有|呢")
    verb = p("说|说|说|讲|聊|说过|谈|说")
    link = p("跟|跟|跟|和|对|同|跟")

    def line(a, b):
        return prefix + a + adverb + sent + link + b + verb + suffix

    other = p("我姐|你同学|他|她|哥哥|我朋友|你父亲|你弟弟")
    yield line("我", "你"), "check"
    yield line("你", "我"), "invite"
    yield line(other, "你"), "pass"
    yield line("你", other), "pass"


def endings(r):
    def p(s):
        return r.choice(s.split("|"))

    lead = p(
        "||||我说，|还有，|这个嘛，|那么|嗯，|听好了，|也就是说，|咦，|啊，|这次|现在|刚刚|可是|喂，"
    )
    q = p("吗|嘛|吗？|吗？|？|么|么？|呢|来着|吗呀|没有|没|啊？||")
    end = p("||。|！|呀|啦|吧|呢|喵|啊|哦")
    obj = p(
        "啥|啥话|什么|哪些话|多少话|啥子话|什么事情|什么事|什么事儿|哪些事|什么东西|什么心里话|啥心事|何事|些什么|什么好话|啥事|什么私事"
    )
    stem = p("有|有|有|有|还有|现在有|哪有|是不是有|刚才有|究竟有|之前有|今天有") + obj
    rel = p("同|向|对|和|跟|跟|跟|跟")
    say = p("说|说|说|说|讲|谈|聊|说说")
    other = p("他|她|我妈|我家里人|你父亲|我弟弟|同学|家人|同事|你同学|你的朋友")
    wish = p("想|准备|要|很想|打算|希望|想要")
    intro = p(
        "有件私事|有个事情|有桩事|有话|有点事|有个秘密|有个故事|有几句|有些话|有几句话|有件事情|有件事|有点心事|有个想法||"
    )
    content = p("点什么|两句|几句|几句话|件事情|点儿事|一些事|点东西|些话|点啥|说我的经历")
    for text, k in (
        ("我" + stem + rel + "你" + say + q, "check"),
        ("你" + stem + rel + "我" + say + q, "invite"),
        (other + stem + rel + "你" + say + q, "pass"),
        ("我" + stem + rel + other + say + q, "pass"),
        ("我" + intro + wish + rel + "你" + say + end, "take"),
        ("我" + wish + rel + "你" + say + content + end, "take"),
        ("你" + wish + rel + "我" + say + content + q, "invite"),
        ("你" + wish + "让" + other + rel + "我" + say + content + q, "pass"),
        (
            p("不用你|不要你|不需要你|不必你|你先不用|暂时不用你|你不需要")
            + p("开口|接话|回复|和我说什么|说话|发言|打扰我|找话题|和我聊天|跟我讲什么")
            + end,
            "withhold",
        ),
    ):
        yield lead + text, k


def eligible(text):
    return 0 < len(text) <= LIMIT


def old_lessons(r):
    from . import affective_data, stance_lessons

    for _ in range(4200):
        yield draw(r)
    for _ in range(1200):
        yield from contact(r)
        yield from ownership(r)
        yield from contrasts(r)
        yield from group(r)
        yield from extra(r)
        yield affective_data.sample(r)[0], "pass"
        yield stance_lessons.sample(r).text, "pass"


def batch(rows):
    return encode([s for s, _ in rows]), torch.tensor([ACTIONS.index(k) for _, k in rows])


@torch.no_grad()
def outputs(m, x):
    return torch.cat([m.eval()(u) for u in x.split(256)]).softmax(-1)


def choice(p):
    # Mirror Contact.readout and invite_session.invitation. Unhandled
    # labels yield to other readers, even at very high confidence.
    prob, idx = p.max(1)
    speak = (idx == ACTIONS.index("invite")) | (idx == ACTIONS.index("new_topic"))
    prob = torch.where(speak, p[:, ACTIONS.index("invite")] + p[:, ACTIONS.index("new_topic")], prob)
    allow = torch.tensor([k in INTERCEPT for k in ACTIONS])[idx]
    return torch.where(allow & (prob >= torch.where(speak, 0.95, 0.93)), idx, 0)


def summary(p, y):
    guess = choice(p)
    label = torch.tensor([ACTIONS.index(k) if k in INTERCEPT else 0 for k in ACTIONS])[y]
    return dict(
        n=len(y),
        exact=int((p.argmax(1) == y).sum()),
        routed=int((guess == label).sum()),
        captured=int(((guess != 0) & (label == 0)).sum()),
        missed=int(((guess == 0) & (label != 0)).sum()),
        swaps=int(((guess != 0) & (label != 0) & (guess != label)).sum()),
    )


def run(steps=3600, seed=512832, name=VERSION):
    start = monotonic()
    dst = ROOT / "adapters" / (name + ".pt")
    report = ROOT / "results" / ("train_" + name + ".json")
    if dst.exists() or report.exists():
        raise FileExistsError(dst)
    torch.set_num_threads(2)
    torch.manual_seed(seed)
    r = random.Random(seed)
    current = {}
    conflict = set()
    for _ in range(2400):
        for s, k in [*pairs(r), *contrastive(r), *endings(r), *perspective(r)]:
            if current.setdefault(s, k) != k:
                conflict.add(s)
    fresh = [(s, k) for s, k in current.items() if s not in conflict]
    r.shuffle(fresh)
    rehearsal = {
        s: k for s, k in old_lessons(r) if eligible(s) and s not in current and k != "ask_other"
    }
    old = list(rehearsal.items())
    r.shuffle(old)
    keep = 2048
    m = Contact.load(PREVIOUS)
    before = {}
    test = {}
    for label, pool in (("new", fresh), ("old", old)):
        test[label] = batch(pool[:keep])
        x, y = test[label]
        before[label] = summary(outputs(m, x), y)
    xf, yf = batch(fresh[keep:])
    xo, yo = batch(old[keep:])
    teacher = outputs(m, xo)
    mask = (teacher.argmax(-1) == yo) & (teacher.amax(-1) > 0.90)
    xo, yo = xo[mask], yo[mask]
    print("fresh", len(xf), "replay", len(xo), "conflicts", len(conflict), "before", before, flush=True)
    opt = torch.optim.AdamW(m.parameters(), lr=0.00105)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=0.00009)
    log = []
    for it in range(1, steps + 1):
        fi = torch.randint(len(xf), (64,))
        oi = torch.randint(len(xo), (44,))
        x = torch.cat((xf[fi], xo[oi]))
        y = torch.cat((yf[fi], yo[oi]))
        loss = F.cross_entropy(m.train()(x), y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        sched.step()
        if it % 450 == 0 or it == steps:
            snap = dict(
                step=it,
                loss=round(float(loss.detach()), 5),
                elapsed=round(monotonic() - start, 1),
                **{label: summary(outputs(m, x), y) for label, (x, y) in test.items()},
            )
            log.append(snap)
            print(snap, flush=True)
    with dst.open("xb") as f:
        torch.save(dict(acts=ACTIONS, model=m.state_dict()), f)
    info = dict(
        scope="Synthetic counterfactual speaker pairs. Random exact-text-disjoint validation for this pass, not independent conversational evaluation. Replay validation may overlap prior stages.",
        seed=seed,
        steps=steps,
        name=name,
        training=len(xf) + len(xo),
        fresh=len(xf),
        replay=len(xo),
        conflicts=len(conflict),
        labels=dict(sorted(Counter(k for _, k in fresh[keep:]).items())),
        before=before,
        log=log,
        sha256=digest(dst),
        parent=digest(ROOT / "adapters" / (PREVIOUS + ".pt")),
        source=digest(Path(__file__)),
        parameters=sum(p.numel() for p in m.parameters()),
    )
    report.write_text(json.dumps(info, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default=VERSION)
    ap.add_argument("--steps", default=3600, type=int)
    ap.add_argument("--seed", default=512832, type=int)
    run(**vars(ap.parse_args()))

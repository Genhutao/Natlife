"""Multi-view action questions and conditional explanations.

Train only on composites and earlier synthetic lesson generators. Counterfactual
history rows use identical words with different outstanding questions; a denial
alone and a denial followed by a replacement are separate speech acts.
"""

import json
import random
from collections import Counter

import torch
import torch.nn.functional as F

from .action_cue import INTENTS, STATES, TARGETS, WHY, ActionCue
from .action_cue_fit import lessons
from .action_perspective_fit import VERSION as PARENT
from .action_perspective_fit import perspective
from .concept_train import ROOT
from .continual import digest
from .reverie import LIMIT, encode

VERSION = "n1_action_direction"
DIMS = tuple(map(len, (INTENTS, TARGETS, WHY)))
NONE = ("other", "recent", "none")


def cross(r):
    def p(values):
        return r.choice(values.split("|"))

    start = p(
        "||||||嗯哼，|那好，|那倒是，|你倒说说，|哎|这个嘛，|那|对啦|另外，|行吧，|我问问，|还有啊，|所以|其实|欸|诶，|啊|再想一下，|可|那好呀，|请问，|嘿，|我呢，|你想，|我说啊，|这会，|然后|对了，|嗯，"
    )
    stop = p(
        "||||？|！|。|啊|啊？|嘛|呢|呢？|呀|啊喂|吗|吗？|啦|喵|吧|哦|吧！|诶|呀？|哇|不|么|不？|么？|嘛。|呀～|吧？|诶。|哦？|~|？|哈"
    )
    state = r.choice(STATES)
    sep = p("|，|，|呀，|，那|，现在|这事，|这件事，|，说起来")
    now = p("|||刚|前面|今天|之前|最初|方才|原来|刚刚|一开始|起初|上回|当时|前一会儿|开头|先前")
    past = p(
        "那道|这道|上次的|前面的|那个|刚才那道|一个|一条|那条|上个|一道|这么个|那|这|前一道|刚刚的|先前的|前头那道"
    )
    motive = p("意图|用意|意思|原因|动机|目的|缘故|理由|打算|初衷|想法|本意|心思|想要什么|出发点")
    why = p(
        "为什么|为啥|为啥要|干吗|为什么要|为啥还|为何|怎么想起|为什么想|为啥想|为啥会|干嘛|干吗要|为什么会|怎么会|为什么又|干嘛要|怎么又|为啥突然|怎么突然"
    )
    ask = p(
        "你想听|你不想弄清楚|你不想知道|想不想知道|你难道没兴趣知道|你有兴趣听听|你都不好奇|你都不好奇一下|你没想知道|有没有兴趣知道|你就没好奇过|不想听|想知道|你竟然不好奇|你也不问问|你不准备问|你想不想了解|你会不会好奇|你是不是不感兴趣|好奇|你还想听|不想知道|你不想问问|你要不要听听|你没有兴趣知道|你一点也不好奇|你难道就不想问|没兴趣听|没兴趣了解|你好奇|你怎么从来不问|怎么也不问一声|想不想弄懂|为什么不问|你不关心|不感兴趣|你打不打算问|想不想听我解释"
    )
    interest = p(
        "你有没有兴趣|你不好奇一下吗|你就没想过吗|你不打算问一问吗|你没兴趣了解|你没兴趣吗|你都没兴趣|你没想知道吗|你没好奇过吗|有点好奇吗|从没想过吗|你想听么|感兴趣不|你真不愿意问我吗|你竟然一点兴趣也没有吗|不想知道吗|你要不要听|你不好奇吗|没兴趣知道|你没问过是吗|居然不好奇"
    )
    test = p(
        "你知道|你有没有了解|你是不是记得|你还记不记得|你可知道|你能说一下|记不记得|你还能记起|请你说说|你记得不记得|你还知道|你能回忆起|你有没有印象|你明白|你能讲讲|你记住|你还记得|你有没有弄懂|你晓不晓得|你可以想起来|你能不能想起|你有没有记住|你是否记得|你有没有记得|记得|还知道|你了解|你想得起来|能记得|你记得|你弄清楚|你能想起"
    )
    tail = p(
        "是否知道|你还记得不|有没有记住啊|你记得嘛|还有印象没|你想起来了没|还说得出来吗|能回忆起来不|记得不|知不知道|你懂了没|你能想起来不|还知道吗|你记得吗|你明白了吗|你晓得吗|你也记住了吗|你知道了不|你了解了吗|想得起来吗|你可以说说吗"
    )
    propose = p(
        "你来猜|你能猜猜|猜一下|猜试看|能猜到|你猜猜看|让你猜猜|你猜一猜|你要不猜猜|凭直觉猜|猜猜看|猜猜|请猜|你可以猜猜|你猜得到"
    )
    direction = p(
        "让你|请你|要你|拜托你|让你去|叫你|请你帮我|找你|喊你|指名让你|非要你|请你来|想让你|希望你|告诉你去|叫你帮我|让你帮忙|问你能否|要你来|让你接着"
    )
    question = p(
        "计算题|算术题|口算题|加法题|乘法题|算式|数学题|乘法|加减法|除法|除法题|算数题|减法题|算术|数字题|算数|运算题|求和题|数字相加的问题"
    )
    task = p(
        "那道题|这个数|那两个数字|这串数字|这笔账|这道数学题|那句话里的数字|这个结果|这几个数|之前的问题|"
        + past
        + question
    )
    maths = p(
        "帮忙算|做计算|算上一次|计算|做口算|算过一次|再算一次|做乘法|算得数|做减法|做除法|算清楚|算算看|心算|算数|算|算过|算了|做加法|接着算|算一遍|算一题|算出结果|再算一遍|解题|算出来|算出答案|算出得数|帮我算下|计算一下|列个式子"
    )
    obj = p(
        "我那段话|那个词|我说的|我前面的原话|第一个词|我的话|这句|这一句|那两个字|那一段|刚才那句话|我上一句|那一串|这句话|那个表情|那句话|那个标点|这个符号|刚才说的内容|原文"
    )
    say = p(
        "照念|照着念|复读|原样念|读一遍|照着讲|照原样复述|复述|重新念|重复|照着重复|再念一遍|学一遍|跟着说|照样说|照着说|复述一遍|重说一遍|照原话念|照抄|照原样重复|模仿我说话"
    )
    note = p(
        "记住|记下|做记录|收藏起来|把那件事记下来|记录下来|记在心里|记这件事|记住那件事|记住那个名字|记下地点|记下我的经历|记下那件事|把这事记住|记得刚才的事|帮我记住|记住这个|记着|把那段经历记下来|记下来|把这件事记下来"
    )
    item = r.choice(("recent", "copy", "math", "note", "math"))
    action = {
        "copy": p(say + "|把" + obj + say + "|" + p("重复|跟读|复述|原样说出") + obj),
        "math": p(maths + "|" + p("做|计算|算|解|算了|回答|接着算") + task),
        "note": note,
        "recent": p(
            "这么发问|这么问|这么说|这么干|这么做|刚刚提问|提那个要求|问问题|问那句话|讲刚才那句话|来问你|提问|问起这事|这样做|那样说|提出那个问题|讲这个|问你这个|那样问|问这事|做这事"
        ),
    }[item]
    instruction = action if item == "recent" else direction + action
    if item == "math" and r.random() < 0.66:
        instruction = r.choice(
            [
                p("问你|问了你|给你出|给你|给了你|出|拿|丢给你|考你|出了|拿出|出给你|请教你|给你出了")
                + past
                + question
                + p("|||让你算|给你做|考你|给你算|让你来解|给你答|问你"),
                p("问你|问了你|想知道|问过你")
                + task
                + p("怎么计算|怎么算|的结果|等于多少|是多少|怎么求|计算出来是多少"),
                "把" + past + question + p("交给你|拿给你|给你算|给你做|发给你|抛给你|拿来问你"),
            ]
        )
    me = p("我|我" + now + "|" + now + "我")
    clue = r.choice(
        (
            me + why + instruction,
            me + instruction + "的" + motive,
            me + instruction + "是想干嘛",
            me + instruction + "图什么",
            why + me + instruction,
            me + instruction + "是为了什么",
            me + instruction + "是" + p("为什么|怎么想的|什么原因|出于什么考虑"),
        )
    )

    def row(text, intent="other", target="recent", reason="none", context=state):
        return ((start + text + stop, context), (intent, target, reason))

    yield row(test + clue, "known", item)
    yield row(me + why + instruction, "known", item)
    yield row(clue + sep + tail, "known", item)
    yield row(ask + me + why + instruction, "curious", item)
    yield row(clue + sep + interest, "curious", item)
    yield row(propose + clue, "guess", item)
    yield row(ask + clue, "curious", item)
    noun = (
        p(
            "我的|我"
            + now
            + "的|我之前的|我提问的|我当时的|我这么问的|我这么做的|我刚刚的|我这次的|我这么说的|我问你的|我提这个问题的|我真正的|我当初的"
        )
        + motive
    )
    yield row(ask + noun, "curious")
    yield row(
        p("你对|对|你难道对|那你对")
        + noun
        + p(
            "不感兴趣|感不感兴趣|不想了解吗|不想知道吗|不关心吗|没兴趣|没什么兴趣|不想问吗|不好奇吗|不想听听|就这么没兴趣|一点都不好奇|没有兴趣吗|有兴趣吗"
        ),
        "curious",
    )
    yield row(noun + sep + tail, "known" if state != "clear" else "other")
    foreign = p(
        "他|她|你弟弟|我爸|小沈|阿泽|室友|我朋友|小美|同事|小雨|小李|同学|人家|老师|小伙伴|那个姑娘"
    )
    yield row(foreign + p("说|想知道|好奇|想听听|问起|在想|还记得|跟我说|居然知道") + clue)
    yield row(
        p(
            "请翻译|用英语说|往下续写|逐字重复|分析这句|照读|照原样说|麻烦复述|学我念|她说|他说|先回答这句话的主语是谁|这是他的原话"
        )
        + p("：|“|，|「|：‘")
        + p(test + "|" + ask + "|" + propose)
        + clue
        + p("”|’||」")
    )
    yield row(foreign + why + instruction)
    yield row(
        p(
            "能|你会|你可不可以|你能不能|你能帮我|拜托|可以|你要不要|你不如|我想请你|我想让你|我还想叫你|接下来请|你接下来能不能|再帮我|你去|咱们|你帮我"
        )
        + action
        + p("|啊|吧|好吗|行吗|行不行|好么|给我看看|可以吗|一下")
    )
    if item != "recent":
        yield row(p("你|你自己|那你|你" + now + "|你刚|你刚才还") + why + action, "self", item)
        yield row(
            why
            + now
            + p("|又|你|你要|你会|你又|还要|你还要|还|你去|你想|你主动")
            + action
            + p("|啊|呀|呢|啊你|了|的|呢你"),
            "self",
            item,
        )
    yield row(
        p("你|你自己|刚才你|你那会儿|你刚才|你后来")
        + why
        + p(
            "补了一条|又给我发了消息|主动发了条消息|主动发来消息|主动找我聊|自己又说了一句|主动说第二句|主动补充|自己又开口|接着跟我说话|又发了一条信息|主动讲下去|接着发信息|主动说了句话|又开口了|接着发了第二条|主动找我说话|主动又发一条|还自己发了一句话"
        ),
        "self",
        "initiative",
    )


def explanations(r):
    def p(values):
        return r.choice(values.split("|"))

    start = p(
        "|||||嗯，|就|哦，|实话说，|啊，|不瞒你说，|呃，|哈哈，|哎，|这个嘛，|对啦|我呢，|其实呀，|嗯嗯，|怎么说呢，|也没什么，|说实话，|我啊，|呐，"
    )
    stop = p(
        "|||||。|啦|呀|啊|而已|的|罢了|吧|诶|嘛|啊！|啊喂|啦。|而已嘛|哦|！|喵|哈哈|啊。|而已啦|唔|呢|噢|哟|就是这样"
    )
    state = r.choice(STATES)
    beginning = p(
        "我就|就是|是|我那时候|就|因为|因为我|我只是|我当时|我其实是|我主要|目的就是|想的就是|我原本|当时我就|只不过|只是|就是|本来我|其实|我这次|理由是|我就是|我那会儿|因为我只|主要是我|我本来|主要也就是|我|真的是|我只不过是|其实我|我原先|我原意是|不过是|我纯粹是|真实的原因是|我本意是|我的目的嘛，就是|本来的想法是"
    )
    see = p(
        "我想看看|想瞧瞧|希望看看|我想看|要试一试|试一下|瞅瞅|测试|考考|检查|试试看|就看|想要检查|在测|想确认|想要确认|想试试看|想测测|想试试|想知道|想检验|在试|确认一下|要确认|想看看|想看|想确认一下|想试一试|想瞧一下|看看|想听听|想看一看|试下|在测试|想测一下|就想看|检验下|是好奇|想看看|要看看"
    )
    person = p(
        "你|你能否|你能不能|你会不会|你到底会不会|你有没有|你是不是会|你是不是能|你会|你是不是|你到底能不能|你能|你是否会|你是不是真的|你可不可以|你会不会偷偷|你会不会又|你能不能真的|你是否可以|你是不是可以"
    )
    last = p(
        "前面的|前面说的|刚才的|之前的|原来的|上轮的|我刚才的|我一开始说的|之前讲的|过去说过的|前面的那些|我之前的|我最开始讲的|我原先说的|那时的|我说的|我给你的|上一条|刚刚说过的|先前的"
    )
    details = p(
        "话|对话|内容|消息|细节|句子|聊天内容|东西|那个词|数字|事|标点|符号|话题|意思|那一句|那个要求|问号|事情|这件事|那段话|问题"
    )
    # Mix lengths explicitly to separate edit precision from response curiosity.
    count_word = p("一|几|两|多|三")
    count = p(
        count_word
        + "句话|"
        + count_word
        + "个字|一句|两句|几个字|句话|一句话|半句话|一个字|一个符号|一个逗号|几个词|一段|一点|点什么|个字|一两个字|东西|点话|一个问号|些东西|一个标点|几句"
    )
    precision = (
        see
        + person
        + p(
            "准确地照做|原封不动地跟读|搞错数字|出错|正确地照做|只照要求说|复述准确|算得对|算准|算对|计算准确|按我说的去做|不差一个字|按我的指令做|一字不漏地复述|按照要求完成|正确地复述|不带其他内容|只说我要求的部分|算错|把题做对|漏掉一个字|说对|照原话念|原样念出来|一字不差|讲准确|答对|把话说完整|完全按要求说|改掉原文|执行到位|算清楚|照着读|按照原话说|准确算出答案|认出那个标点|把话说对|多此一举|少说点什么|漏掉数字|把字写错|不小心念错|把原话改掉|把结果算对|做错题|把答案算出来|把我的话改掉|加上别的字|把别的字也加进去"
        )
    )
    extra = (
        see
        + person
        + p(
            "多说|多加|多写|加上|自己加|自己多说|少说|再加|又多说|再说|另外加上|添上|多打|擅自加|随手多加|少念|省略|多读|擅自多说|漏掉|再多讲|再多答|擅自加上|另外写|不小心漏了"
        )
        + count
    )
    focus = r.choice(
        (
            see
            + p(
                "你还记不记得|你还记得|你记不记得|你还记着|你会不会忘记|你是否记得|你是否注意过|你到底记不记得|你还能记住|你能不能想起|你记得|你有没有留意|你会不会记住|你是不是还记得|你有没有忘掉|你是否还记得|你能不能记住|你有没有在听|你有没有注意到|你听没听到|你有没有记得"
            )
            + last
            + details,
            see
            + person
            + p(
                "仔细听|认真听|记住这件事|跟上我的思路|在意前面的话|记得上一轮|记住我说的每句话|分心|注意前面的话|一直有在听|记住我的话|忘记我们聊的东西|想起来之前说过什么|听我讲话|记住上下文|关注前文|记住对话|回忆起刚才聊的内容|留意这些细节|注意到这个标点|记住前一句|正确回想|注意听我说话|记得刚才聊了什么|把之前说的都忘了|记起前面说过啥|记住前面发生的事情|留意上下文|记住刚才的对话|还记得刚才说什么|留心我说的话"
            ),
        )
    )
    reaction = r.choice(
        (
            see
            + p(
                "你怎么|你会怎么|你打算怎么|你会咋|你咋|你能怎么|你会如何|你是怎么|你接下来怎么|你要怎么|你会怎样|你如何|你将怎么|你会不会|你准备怎么|你会不会主动|你接下来会怎么"
            )
            + p(
                "接话|往下接|反应|回答我|回应|接招|作答|接着说|往下说|答|回答|接|回应我|说|回答这个问题|应付|理我|接上我的话|接下去|应对|回复|回我|接住这句话|搭话|回答它|接住|接口|表现|应答|接下句|答我|回复我|继续聊天|接这句话|问我为什么"
            ),
            see
            + p(
                "你的反应|你的回应|你会有什么表现|你的回答是什么|你到底会回什么|你会回什么|你会说啥|你的回答|你有什么反应|你会做什么|你第一时间的反应|你会给出什么答复|你的第一反应|你会怎么做|你有啥反应|你有什么回应|你会不会追问|你的表现如何|你接下来会说啥|你会不会好奇|你的回复|你有什么想法"
            ),
        )
    )
    playful = p(
        "想逗你|想逗一逗你|在逗你玩|来逗你玩|想跟你开玩笑|想和你开个玩笑|为了逗你一下|想逗一下你|想逗你一下|图好玩|开个小玩笑|开玩笑的|想开个玩笑|想捉弄一下你|想跟你玩一玩|为了好玩|觉得有趣|想打发时间|图个乐|想玩玩|图个乐子|想找点乐子|想闹着玩|想找个乐子|闲得慌|想跟你闹着玩|图个开心|逗逗你而已|在开玩笑|觉得很好玩|闲着没事|想和你开玩笑|觉得有意思|想开个小玩笑|好玩才这么做的|来找乐子|想逗逗你|闹着玩的|想逗你开心|想和你玩儿|逗你|想玩个游戏|觉得挺有意思|有点无聊|觉得挺好玩|我闲的|来玩一下的"
    )
    test = p(
        "想做个小测试|在测试你|试你一下|要测试下你|测试你的|做了个测试|小测验|考考你|想考验你一下|测试而已|想小小测试一下|做个试验|打算试试你|试试看|打算考考你|想测试下|试一试而已|想测试一下你|给你做个测验|做个小实验|试探一下你|想考考你|测测你|想测一下|测一下|做个测试|想测试一下"
    )
    denial = p(
        "其实不对|不对|你搞反了|猜反了|不|错了|猜错了|不对呀|猜偏了|不是|不是哦|没有啦|好像不对|你猜错了|你误会啦|不对不对|才不是|你没猜中|并不是|也不对|不是这样|别瞎猜了|说错了|理解错了|你理解反了|不是这个|你这可猜偏了|说反了|这回答不对|都不是|别乱猜|你理解错了|没有啊|不是这个意思|才不是哦|不是那个原因|你记错了|不是这样的"
    )
    negate = p(
        "没说|不是|并没|并没有说|并不是|根本没|没想|才没|没打算|没有|没想过|不想|并不想|不是为了|没说过要|没说过|绝对不是|又没有|真没有|才不是|哪有|也不是|不是说要|真没想过|没那个意思要|才没想|并非|肯定没|可没有|没有在|还没|怎么会是|可没想|不打算|没有想|没准备|没说是为了|没说是想|没说是|不是在"
    )
    rejected = (
        p(
            "||我|我|我真的|我之前|我可|我从来|我当时|我其实|我根本|没啦，我|不，我|没啊，我|错啦，我|我并"
        )
        + negate
        + p(
            "测试你|在考你|测试|考你|想逗你|考验你|想试试你|测你|玩|逗你玩|试探你|想看你的反应|看你的反应|考考你|跟你开玩笑|逗你|做测试|想测试你|试你|看看你怎么回答|在测你|想考你|开玩笑|想考验你|想要试试你|看你怎么回答|想看你怎么答|想看看你的反应|试试你|在做实验|想测你|想跟你玩|想看你怎么回答|试你一下|试试看|纯粹为了好玩|想考考你|测试一下你"
        )
    )

    def item(text, act="other", kind="none", context=state):
        return ((start + text + stop, context), (act, "recent", kind))

    for reason, content in (
        ("precision", precision),
        ("precision", extra),
        ("attention", focus),
        ("response", reaction),
        ("playful", playful),
        ("unspecified", test),
    ):
        opening = p("|||" + denial + "，|" + denial + "，|" + denial + "啊，|" + denial + "啦，")
        text = opening + beginning + content
        ask = p("asking|asking|offered|offered|told")
        yield item(text, "tell", reason, ask)
        if r.random() < 0.42:
            yield item(text, context=p("clear|observed"))
        if r.random() < 0.3:
            yield item(
                p(
                    "如果|万一|要是|假如|假设|倘若|你觉得|你猜|难道|你以为|你怎么会觉得|你是不是觉得|你是不是以为|如果说|假如说|要是说|会不会是|假如说当时"
                )
                + beginning
                + content
                + p("呢|的话呢|你会怎样|你信吗|呢？|怎么办|吗|会怎么样|会怎样|的话")
            )
        if r.random() < 0.24:
            yield item(
                p("别人|小禾|他|她|我的朋友|那个学生|老师|阿嘉|小柳|奶奶|他其实|她只是|姐姐|同学|小狗")
                + content
            )
    compact = (
        p("我|我|其实我|不是，我|我又|我才|人家|我那会|我真|当时我|我根本|我刚才|我也|我先前")
        + p(
            "不是在|不是想|没说过要|不是为了|并不想|并非在|没想过要|又没在|没在|不是来|可没想|并不是在|不是要|哪有在|没有在"
        )
        + p(
            "考你|测验你|试探你|试你|测试你的能力|逗你|考验你|测试你呢|测你|试试看|玩|开玩笑|追求好玩|玩游戏|逗你玩|试试你|看看你的反应|考考你|试试你的本事|看你的反应|测你的水平|检查你|测试什么|测试你的表现|试探什么"
        )
    )
    yield item(compact, "retract", context="told")
    yield item(compact, "deny_guess", context="offered")
    yield item(compact, context=p("asking|observed|clear"))
    yield item(rejected, "retract", context="told")
    yield item(rejected, "deny_guess", context="offered")
    yield item(rejected, context=p("clear|observed|asking"))
    yield item(denial, "deny_guess", context="offered")
    yield item(denial, "retract", context="told")
    wrong = p(
        "不是什么测试|我并没有测试你|才不是测验|没打算考你|我并不想考你|不是在逗你|不是想和你玩|我没有开玩笑|并不是为了好玩|没打算逗你|不是想看你的反应|不是因为无聊|没有在考你|我才不是在测试你"
    )
    reason, good = r.choice(
        [("attention", focus), ("precision", precision), ("playful", playful), ("response", reaction)]
    )
    yield item(
        wrong
        + p("，其实我|，而是|，是|，我是|，我只是|，我其实|，只是|，主要是|，我只|，反而是")
        + good,
        "tell",
        reason,
        p("offered|told|asking"),
    )
    stop_it = p(
        "先不解释|不要猜了|别再问我了|我不告诉你|暂时没法告诉你|我还不想告诉你|暂时不说|我不打算说了|先不告诉你|你先别问|保密|这次先不讲|暂时不想告诉你|不想跟你讲|不方便透露|我还不准备说|这个先保密|先卖个关子|暂时不想解释|不想和你说这个|改天再告诉你|还是不讲了|我先不说了|先不说理由|不想告诉你|不想说原因|秘密啦|不要再猜了"
    )
    yield item(stop_it, "release" if state in ("asking", "offered") else "other")
    yield item(
        p(
            "我不知道|我也不知道|不知道|没想好|我不清楚|没搞明白|你觉得呢现在|怎么回答|我还没想好|这个我不知道|我也不清楚|我不晓得|也许吧|还没想明白|我不知道诶|我没听懂|你看我怎么了|我今天心情不太好|我觉得很无聊今天|我现在无聊|我有点难过|你不觉得我很无聊吗|我觉得我很难过|我想哭|我想吃东西|我特别紧张|不想动|我好想你|我确实想你了|我今天过得不太好|你想和我开玩笑吗|你喜欢开玩笑吗|你就这么喜欢我吗|为什么你不记住我说的话|你是不是在复读|别一直重复|复述给我听|你干嘛老重复我的问题|你就知道重复吗|你能不能别重复了|我想让你继续算|你会不会算|你算错了|你说得对|我刚才没说清楚|你答对了|你没听懂吧|你理解了吗|你要算对|你有记忆吗|我想知道你会不会算数|好玩吗|你懂了吗|我要你原样念出来|别多说一个字|别多加内容|你是不是想试我|我不懂你为什么喜欢我"
        )
    )


def course(seed):
    from . import affective_data, invitation_fit, stance_lessons

    r = random.Random(seed)
    rows = {}
    for _ in range(2200):
        # Early replay labeled denials as ordinary chitchat irrespective of a
        # pending guess. Do not use those ordinary labels in contested states.
        rows.update((k, v) for k, v in lessons(r) if v != NONE or k[1] not in ("offered", "told"))
        rows.update(perspective(r))
    for _ in range(4200):
        for text in [
            affective_data.sample(r)[0],
            stance_lessons.sample(r).text,
            invitation_fit.draw(r)[0],
        ]:
            rows.setdefault((text, r.choice(STATES)), NONE)
    for _ in range(4200):
        rows.update(cross(r))
        rows.update(explanations(r))
    return {k: v for k, v in rows.items() if 0 < len(k[0]) <= LIMIT}


def tensors(pairs):
    x = encode([s for (s, _), _ in pairs])
    z = F.one_hot(torch.tensor([STATES.index(k) for (_, k), _ in pairs]), len(STATES)).float()
    y = torch.tensor([[INTENTS.index(u), TARGETS.index(v), WHY.index(w)] for _, (u, v, w) in pairs])
    return x, z, y


@torch.inference_mode()
def metrics(net, x, z, y):
    net.eval()
    results = torch.cat([net(a, b) for a, b in zip(x.split(256), z.split(256), strict=True)])
    axes = results.split(DIMS, -1)
    match = torch.stack([p.argmax(-1) == q for p, q in zip(axes, y.T, strict=True)], dim=1)
    return dict(
        correct=match.sum(0).tolist(),
        all=int(match.all(1).sum()),
        false_positive=int((~match[:, 0] & y[:, 0].eq(0)).sum()),
    )


def run(seed=517813, steps=3100):
    dst = ROOT / "adapters" / (VERSION + ".pt")
    report = ROOT / "results" / ("train_" + VERSION + ".json")
    if dst.exists() or report.exists():
        raise FileExistsError(dst)
    torch.manual_seed(seed)
    torch.set_num_threads(2)
    rows = course(seed)
    held = set(random.Random(seed).sample(sorted(set(x[0] for x in rows)), 4096))
    pairs = sorted(rows.items(), key=lambda row: row[0][0] not in held)
    n = sum(x[0] in held for x in rows)
    x, z, y = tensors(pairs)
    val = x[:n], z[:n], y[:n]
    m = ActionCue.load(PARENT)
    before = metrics(m, *val)
    opt = torch.optim.AdamW(m.parameters(), lr=0.00115)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=0.00008)
    pools = [(y[n:, 0] == i).nonzero()[:, 0] + n for i in range(DIMS[0])]
    counts = Counter(v[0] for _, v in pairs[n:])
    stats = []
    print(len(rows), n, counts, before, flush=True)
    for i in range(1, steps + 1):
        m.train()
        idx = torch.cat(
            [torch.randint(n, len(pairs), (84,))] + [p[torch.randint(len(p), (3,))] for p in pools]
        )
        logits = m(x[idx], z[idx]).split(DIMS, dim=-1)
        losses = [F.cross_entropy(p, q) for p, q in zip(logits, y[idx].T, strict=True)]
        loss = losses[0] + 0.62 * losses[1] + 0.83 * losses[2]
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        sched.step()
        if i % 500 == 0 or i == steps:
            stat = dict(step=i, loss=round(float(loss.detach()), 6), **metrics(m, *val))
            stats.append(stat)
            print(stat, flush=True)
    with dst.open("xb") as f:
        torch.save(dict(model=m.state_dict(), schema=(INTENTS, TARGETS, WHY, STATES)), f)
    out = dict(
        training=len(pairs) - n,
        valid=n,
        valid_strings=len(held),
        train_counts=counts,
        steps=steps,
        seed=seed,
        before=before,
        stats=stats,
        parameters=sum(p.numel() for p in m.parameters()),
        sha256=digest(dst),
        parent=digest(ROOT / "adapters" / (PARENT + ".pt")),
        source={
            key: digest(ROOT / (key + ".py"))
            for key in (
                "action_cue",
                "action_cue_fit",
                "action_perspective_fit",
                "action_direction_fit",
                "invitation",
                "affective_data",
                "stance_lessons",
                "invitation_fit",
                "reverie",
            )
        },
    )
    report.write_text(json.dumps(out, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    run()

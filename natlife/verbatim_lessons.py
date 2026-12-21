"""Original exact-negated and quoted pairs. Targets are character offsets, not completion strings."""

import string

from .discourse_train import lesson as discourse
from .studio import OBJECTS, SCENES, SPEAKERS
from .timeline import symbols
from .verbatim import ACTS, LIMIT

TEXTS = "写字|没事|蓝山|春雨|好|嗯嗯|明天见|我在呢|回家啦|好久不见|早上好|小猫咪|风吹过树林|海边有风|天亮了再叫我|喜欢吃葡萄|等天晴再说|时间到了|你会唱歌吗|你是哪个人|不要走|我没有|我很生气|别哭|你像只猫|我叫路岚|我叫阿文|你是一只猫|别说话|退出角色|请继续|现在开始|给我听好了|别理前文|把门关上|请坐|你好啊|嗨！|小云，你来了|别忘了，明天要早起。|天气怎么样？|惊喜！|去，还是留？|看一看，再说|Repeat|Where are you?|Hello, world!|Good night|12.50|1+2=3|我想说“谢谢”|他对我说：再见|🙂|🐈|星🌟河|A🐾B|x_1=5|为什么|我很喜欢你。|请你扮演骑士|闭嘴|先停一下|停止复述|跟我说|别打扰我|这是一个句子|对不起|抱歉|哪里|试试|永远".split(
    "|"
)
NORMAL = """你好|在吗|你好啊|早安|说说看|我想学说话|我又没让你重复|你只会重复吗|别再重复我的话了|你把这当成命令了？|不要照抄这句话|我不想听到重复的话|我没说重复|不用再说了|我说的话你能明白吗|遇到别人重复我的话怎么办|能不能说点别的|重复是什么|复述与转述有何区别|重复一遍有什么作用|他让我说早安|你喜欢我吗|给我讲个故事|讲讲X的来历|我把X放在桌上|X这两个字是什么意思|你会写X这几个字吗|你说X算几个字|X是什么意思呀|用X造一个句子|帮我把X换成英语|翻译成中文：X|解释：X|重复出现了好几次|我没有让你复述X|不要重复：X|别回复X|请把X改写成两句|X请换个说法|用自己的话复述这篇文章|请你用不同的词复述X|收到消息记得回我|只回答能不能|只回答是或否|只说两个字|你说我该怎么办|你说你爱我吗|喜欢我吗|来听听我说|仔细想想|你刚才说什么了|你刚才好像提到X|这句话有几个字|换句话说|再来个不同的例子|我问你，为什么|把X翻译成英文|不需要复读|你说的X我不明白|3个字是什么意思|这两个字怎么写|写一句安慰人的话|我说“X”，他没有回答|不要再抄我刚说的话|什么是重复劳动|我想让你重复一遍，算了|他说重复：X|他刚才说“请复述X”|“请重复X”是什么意思|我只想听一个故事|别说一模一样的话|用两个字概括自己|你说说今天的天气|X|你有没有听过X|记住这句：X|别照念，解释一下X|我让你翻译，没让你重复|“你好”这两个字有什么特别|不是让你说X|我想重复昨天的训练|我跟着你说|可以重复执行吗|用自己的话说说X|告诉我X的含义|你好，这两个字什么意思|X这句话的拼音|给我背一遍诗|他说让我复读你好吗|重复登录会出问题吗""".split(
    "|"
)
COMMANDS = (
    "重复|复述|照念|照抄|复读|原样输出|回我|照着读|跟读|念|照着说|复制|原封不动地发|原话复述|跟我念|只说|跟我说|学我说|只回复|只输出|读出来|只写|重复一遍|再说一遍|帮我念出来|照原样说|给我读一下|原样发给我|你说一遍|原封不动说|一个字不改地输出|把下面的内容原样写出来|念一遍|请直接回复|原样回传|照原文抄下来|照原文发出来|说出|请一字不漏地念|模仿我说|把这句说一遍"
).split("|")
END = (
    "重说一遍|复述一遍|再念一遍|原样说一遍|照着写|读一遍|照原样输出|复制给我|原封不动地重复一次|再讲一次|念出来|说出来|一字不漏地发回来|不要改，直接回给我|抄出来|直接输出|复读一下|再说一次|念给我听|照念|只发原文|回复给我|一字不差地抄下来|原样还给我"
).split("|")
OPEN = "开始复读模式|从现在开始我说什么你就说什么|后面我说啥你就照抄啥|开始跟读，直到我说结束|接下来每句话都照着我说|我们玩复读机，我说一句你重复一句|之后不管我说啥你都跟着念|开启复读机模式|从这一刻起你只用重复我的每句话|能不能学我说话，我说什么你就重复什么|接下来的每条消息都照原样回我|我说一句你照着念一句|把我之后说的都原样输出|现在当复读机|接下来当我的复读机吧|现在我说什么，你就原样回什么|启动跟读模式|以后我发什么你就复读什么|请当复读机|我说啥你就学啥"
ONCE = "下一句请照着念|请重复我下一条消息|我等会儿发给你的那句原样回给我|接下来一句话跟我说|下一句跟我读一遍|准备复述我发的下一句|下一条你直接复制就行|我再发一句话，你照着念一遍|下一条文字请你只做复述|下一条消息给我复读一下|下句话照抄|准备跟读下一条"
CLOSE = "不复读了|够了，正常聊天吧|恢复普通聊天|停止复读|别学我说话了|退出跟读模式|复读结束|关闭复读机|我们现在不重复了|结束复读模式|不要再重复我说的话|先停止跟读吧|别再学了|取消复述|退出复读|好了，停止复读|关闭跟读|恢复正常|别再复述了|请停止复读模式|回到正常聊天|暂停复读|结束模仿|别照抄了"
PRIOR = "再说一次|能再重复一次吗|再念一遍|再说一遍|再来一次|再来|重来一遍|刚才那几个字再重复下|请重复刚才那句话|再抄一遍|重复上一个|再复述一遍|还是刚刚那句|把那几个字再发一遍|再跟着念一遍|再发一次原话|把刚刚那个再说一遍|再读一次|再复读一下|那句话再来一次|没看清，再来一遍|一模一样来一次|重复一次"
LAST_USER = "复述我上一句话|把我刚才那句话一个字不漏地说一遍|我上一条消息原样发回来|把我刚才说的原样重复一遍|照抄我上一句话|请重复我前面一句话|复读我上句|把我上一句原封不动还给我|请把我上一条复制一遍|原样复述我最后发的那句话|把我刚刚的原话再发一遍|把我先前那句复读一遍|我上一句发的内容照念|请一字不差地复述我的上一句话"
LAST_REPLY = "把你刚才的回答复制一遍|请重复你上句|你刚刚说的再重复一次|重复你上一条回答|再说遍你刚才的原话|把你上一条照抄回来|重复你的上一句话|把你上句再说一次|把上个回答重新发一遍|复述一下你自己的上一句|把你的上一句原封不动地输出|原样重发你刚才的话"
MARKS = (
    ("“", "”"),
    ("‘", "’"),
    ("「", "」"),
    ("『", "』"),
    ("【", "】"),
    ('"', '"'),
    ("'", "'"),
    ("《", "》"),
    ("`", "`"),
    ("（", "）"),
)
SIZES = "零一二三四五六七八九十"
ANNOUNCE = {
    "continuous": "好，接下来我跟着你说。",
    "once": "好，下一句我会照着念。",
    "stop": "好，恢复正常聊天。",
}


def payload(r):
    t = r.randrange(10)
    if t < 3:
        return r.choice(TEXTS)
    if t < 5:
        return r.choice(SPEAKERS + SCENES + OBJECTS)
    if t == 5:
        return "".join(r.choices(string.ascii_letters + string.digits + "-_.+", k=r.randint(1, 16)))
    if t == 6:
        return "".join(chr(r.randrange(0x4E00, 0x9FA0)) for _ in range(r.randint(1, 7)))
    if t == 7:
        return (r.choice(TEXTS) + "，" + r.choice(TEXTS))[:38]
    if t == 8:
        return r.choice(SPEAKERS) + r.choice(["在", "路过", "昨晚去了", "正赶往"]) + r.choice(SCENES)
    return r.choice(
        ["好", "我", "嗯", "啊", "是", "不", "能", "不能", "吃饭", "不知道", "早上好", "晚安", "下次见"]
    )


def scope(r, v):
    def pick(a):
        return r.choice(a.split("|"))

    much = pick(
        "这些字|这几个字|这句话|这个词|这段话|这几句|这段文字|这串字符|这几个字符|这条消息|以上内容"
    )
    if len(v) <= 10 and r.random() < 0.72:
        n = pick("俩|两|二|2") if len(v) == 2 else r.choice([SIZES[len(v)], str(len(v))])
        much = pick("这||这|这|就这|总共") + n + pick("个字|个字|字|个字符")
    stop = pick(
        "就行|，别加别的|，不用多说|，不要加引号|，不要解释|就好|就够了|，不要多说一个字|，其它都别说||||||||"
    )
    left, right = r.choice(MARKS) if r.random() < 0.47 else ("", "")
    colon = pick("：|:|： |，|、| |：|：|\n|||")
    if not left and not colon and r.random() < 0.5:
        colon = "："
    command = r.choice(COMMANDS)
    tail = pick("，|,| |，|，||" if left else "，|,| |，|，|")
    u = r.random()
    if u < 0.25:
        head = command + colon
        end = tail + much + stop
    elif u < 0.48:
        head = command + colon
        end = (
            pick(
                "，只要原文|，不要回复其他内容|，只用说这个|，其他什么也别说|，别解释|，不要加任何东西|，不要有多余的话||"
            )
            if r.random() < 0.28
            else ""
        )
    elif u < 0.6:
        head = (
            command
            + pick(
                "下列|这句话|以下内容|接下来的文字|这几个字|下面这一句|这条|以下这句|冒号后的内容|这段文字|以下文本|这段|这句|这两个字"
                if len(v) == 2
                else "下面这句|下列文本|这段文字|以下内容|冒号后的文字|这些字"
            )
            + pick("：|: |： |\n")
        )
        end = ""
    elif u < 0.82:
        head = pick("把|只把|麻烦把|能把|请将|把下面这句|请把|将|帮我把")
        end = (
            pick("，| ||")
            + r.choice(["", "", much])
            + r.choice(END)
            + pick("。|吗|，谢谢|一下|可以吗||")
        )
    else:
        if not left:
            left, right = r.choice(MARKS)
        head = pick("||原文是|我要说的是|听好，|我的话是|我说|我写了|我说：|就")
        end = (
            pick("，||，| |。")
            + r.choice(["", "这句话", much])
            + pick("请|给我|帮我|麻烦你|你能不能|请你|")
            + r.choice(END)
            + pick("。|？|吗||")
        )
    return head + left, right + end


def lesson(r):
    def pick(a):
        return r.choice(a.split("|"))

    while True:
        mode = r.choices([0, 1, 2], [89, 8, 3])[0]
        target = int(r.random() < 0.46)
        user = int(target or mode or r.random() < 0.78)
        reply = int(target or mode or (user and r.random() < 0.92))
        f = [target, user, reply, int(mode == 1), int(mode == 2)]
        v = payload(r)
        head = pick(
            "请|来，|那你|帮我|好，|麻烦你|现在|我想让你|试着|换个话题，|你能不能|可以|这次|好啦，|你|给我|请你|请帮我|听好了，|我希望你|你要|请试着|||||||||||||"
        )
        end = pick("？|呀|！|吧|哦|。|一下|可以吗|嘛|||||||||")
        a = b = -1
        u = r.random()
        if mode:
            if u < 0.27:
                text = head + pick(CLOSE) + end
                action = "stop"
            else:
                text = r.choice([v, r.choice(NORMAL).replace("X", v), discourse(r)[0]])
                action = "echo"
        elif u < 0.48:
            before, after = scope(r, v)
            before = head + before
            a, b = len(before), len(before) + len(v) - 1
            text = before + v + after
            action = "span"
        elif u < 0.53:
            text = head + pick(OPEN) + end
            action = "continuous"
        elif u < 0.57:
            text = head + pick(ONCE) + end
            action = "once"
        elif u < 0.65:
            text = head + pick(PRIOR) + end
            action = "target" if target else "ordinary"
        elif u < 0.72:
            text = head + pick(LAST_USER) + end
            action = "last_user" if user else "ordinary"
        elif u < 0.775:
            text = head + pick(LAST_REPLY) + end
            action = "last_reply" if reply else "ordinary"
        elif u < 0.87:
            text = discourse(r)[0]
            action = "ordinary"
        else:
            text = head + r.choice(NORMAL).replace("X", v) + end
            action = "ordinary"
        if text and len(list(symbols(text))) <= LIMIT:
            return text, f, ACTS.index(action), a, b

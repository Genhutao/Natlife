"""Resolve answer-format edits against user turns, independently of what Galaxy guessed."""

import re
from dataclasses import dataclass

from .dialogue_focus import CHANGE
from .life_memory import SENSITIVE

BINARY_REQUEST = re.compile(
    r"(?:请|拜托|你|就|直接|只用|只要|只需|只许|只|简单|正面|正经|一句话|用|回答|答复|回|说|告诉|我|选|给|个|字|[:：，, ])*+"
    r"能(?:或者|还是|或是|或|和|跟|以及|/|、|，|,|与|、或)?不能"
    r"(?:就行|就可以|就好|即可|二选一|里面选|选一个|两个字|别解释|不要解释|不用解释|就够了|好了|就完了|吧|啊|呀|哦|了|嘛|呢|[ ，,。！？!?])*"
)
REQUEST_AGAIN = re.compile(
    r"(?:你倒是|你|就|直接|快点|快|好好|认真|赶紧|请|那|先|正面|重新|再|能不能|能否|能|可以|麻烦|所以|到底|现在|给我|还没|没有|怎么不|为什么不|怎么没|别绕了|别岔开话题|[ ，,])*+"
    r"(?:回答|答复|答|回应|回复|回)(?:我|一下|刚才|上面|之前|的|那|个|问题|吧|呀|啊|呢|哦|嘛|喂|了吗|好吗|可以吗|一次|行不行|[，,。！？!?… ])*"
)
NOISE = re.compile(
    r"^(?:你好[呀啊喵]?|哈喽|嗨|在吗|嗯|哦|好吧|谢谢|再见|早安|晚安|[？?]+)[啊呀哦呢喵。！？!? ]*$"
)
# Direct bids addressed to the assistant. Do not capture mentions inside quotation or task text.
BOND = re.compile(
    r"^(?:请问|我想问问?|我想知道|我问你|说真的|说实话|那|所以|到底|真的|其实|你觉得|难道|亲爱的|[ ，,])*+"
    r"(?:你[^，。,“”？?]{0,10}?(?:爱|喜欢|想|讨厌|烦|关心|在意|在乎|想念|嫌弃|记得|记住|忘记|想起|敷衍|搪塞|糊弄|理解)(?:上|过|着|的)?我"
    r"|你[^，。,“”？?]{0,12}(?:爱意|爱情|好感|感情|情感|情绪|自我意识|意识|灵魂|主观感受|认真听|知道自己存在)"
    r"|(?:爱不爱|喜不喜欢|想不想|想|喜欢|讨厌|爱)我|我(?:对你重要|(?:也|很|好|真|真的|有点|非常){0,3}(?:爱上?|喜欢上?|想念?)你)"
    r"|(?:我们|我是你).{0,6}朋友|(?:是|所以是)?我(?:不值得被爱|不够好|太糟糕|很差|做错)"
    r"|(?:能|可以)?(?:给我(?:一个)?拥抱|抱抱我|抱我一下)|我想要(?:一个)?拥抱)"
    r"[了的吗嘛吧么呀啊啦呢哦不喵没，,。！？!?…~～ ]*$"
)
CAPABILITY = re.compile(
    r"(?:当(?:我|一个)|成为|做我|做一个|理解|懂我|读懂|听懂|看懂|听明白|明白|体会|陪(?:陪)?我|听我聊|记住(?:所有|每|一切|这段|我的话|聊天)|永远记得|知道我|看到|看见|听到|看得到|听得到|看我的|读心|读我的心|走到我|替我|来我家|拿起|给我倒|到我身边|在现实|保证|控制|操作|给我打电话|帮我发|打电话|说中文|说汉语|用中文|讲中文|看中文|读中文|写代码|写程序|编程|编写|写诗|写小说|讲故事|写故事|改写)"
)


def is_bid(q):
    if len(q) > 90 or re.search(
        "翻译|写一|写段|台词|造句|什么意思|怎么回|假设|演一|扮演|比如|“|「|《|他|她|别人|室友|同学|朋友喜欢|朋友爱|帮我分析|上周|昨天|前天|上次|记得我.{1,20}(?:什么|哪|怎么|吗)|之前|刚才|过去|以前|为什么说|我说的是|我喜欢的|你说我|谁|哪个|哪儿|哪里|多少|告诉我",
        q,
    ):
        return False
    if BOND.fullmatch(q) or re.fullmatch(
        r"(?:那|所以)?(?:你)?为什么(?:你)?(?:不|不能|不会)(?:像人一样)?(?:爱|喜欢|恋爱|爱上)我?[呢啊嘛？?。 ]*",
        q,
    ):
        return True
    if not CAPABILITY.search(q):
        return False
    if re.search("能否|可不可以|能不能|会不会|(?:吗|么|嘛|不|[?？])[呀啊喵呢嘛?？!！。 ]*$", q):
        return bool(
            re.match(
                r"^(?:那|请问|所以|我想知道|我想问|你|到底|真的|还|现在|能|会|可|愿意|是否|有没|帮我|理解我|明白我|懂我|听懂我|看懂我)",
                q,
            )
        )
    return False


def directive(q):
    if len(q) > 100:
        return ""
    stripped = re.sub(r"[「」“”'\"‘’\s]", "", q)
    if (
        "能" in stripped
        and "不能" in stripped
        and BINARY_REQUEST.fullmatch(stripped)
        and stripped not in {"能不能", "能不能？", "能不能?"}
    ):
        return "binary"
    if "答" in stripped or "回" in stripped:
        if REQUEST_AGAIN.fullmatch(stripped):
            return "direct"
    return ""


@dataclass(frozen=True)
class Focus:
    messages: list
    style: str = ""
    recovered: bool = False
    missing: bool = False


def resolve(messages):
    q = messages[-1]["content"].strip()
    # Look for an inline constraint without dropping the question that precedes it.
    for m in re.compile(r"[，,。；;?？!！\n]").finditer(q, max(len(q) - 101, 0)):
        lead = q[: m.start()].strip()
        if len(lead) > 3 and directive(q[m.end() :]) == "binary":
            return Focus([*messages[:-1], dict(role="user", content=lead + "？")], "binary")
    style = directive(q)
    if not style:
        return Focus(messages)
    for i in range(len(messages) - 2, -1, -1):
        item = messages[i]
        if item["role"] != "user":
            continue
        v = item["content"].strip()
        if directive(v):
            continue
        if NOISE.fullmatch(v) or SENSITIVE.search(v) or CHANGE.match(v):
            break
        return Focus(messages[: i + 1], style, True)
    return Focus(messages, style, False, True)


REACTION = re.compile(r"[!！?？]+|[哇啊诶呀欸哦]+[!！]+")
RETURN_OBJECTION = re.compile(
    r"(?:我|可|谁|没|有|别|你|让|叫|要|说|不|用|怎么|就|突然|擅自|自己|再|又|倒是){1,14}回来[的啊呀了呢吗嘛？?！!。 ]*"
)


def is_reaction(messages):
    """Only continue an actual user bid. A cat-like suffix alone does not activate a role."""
    from .roles import KEEP_ROLE

    q = messages[-1]["content"]
    if not (REACTION.fullmatch(q) or (RETURN_OBJECTION.fullmatch(q) and KEEP_ROLE.search(q))):
        return False
    for item in reversed(messages[:-1]):
        if item["role"] != "user":
            continue
        prior = item["content"].strip()
        if REACTION.fullmatch(prior) or directive(prior):
            continue
        return is_bid(prior)
    return False


def performance(role, q):
    """Classify a scene beat without using past assistant identities to decide whether to exit."""
    if not role:
        return None
    from .roles import KEEP_ROLE
    from .scenes import dramatic

    if not (
        KEEP_ROLE.search(q)
        or re.fullmatch(r"[!！?？…]+|[哇啊诶呀欸哦]+[!！]+", q)
        or directive(q) == "direct"
        or re.fullmatch(
            r"(?:你)?(?:喜欢|喜不喜欢|爱|爱不爱|会想|想|想不想)我[了的嘛吗么啊呀喵呢？?~～ ]*|陪我一下|我今天心情不好|我有点不开心|我想你陪陪我|有没有想我|什么意思[?？]?",
            q,
        )
    ):
        return None
    context = role.detail + " " + role.cue
    if dramatic(role):
        return "反派"
    for name, pattern in [("小猫", "猫|喵"), ("骑士", "骑士"), ("侦探", "侦探")]:
        if re.search(pattern, context):
            return name
    return "伙伴"


def performance_input(role, messages):
    from .performance_practice import setting

    q = messages[-1]["content"]
    voice = performance(role, q)
    # Preserve the user's reaction, not a previous incorrect announcement of an exit.
    if re.fullmatch(r"[！!]+", q):
        q = "！"
    prior = []
    if len(messages) >= 3 and messages[-2]["role"] == "assistant" and directive(q) == "direct":
        prior = messages[-3:-1]
    return [dict(role="system", content=setting(voice)), *prior, dict(role="user", content=q)]

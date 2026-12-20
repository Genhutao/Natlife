"""Short-lived reference resolution. Never infer a user's fact from an assistant reply."""

import re

CORRECTION = re.compile(r"^(?:不对|我?说错了|纠正一下|更正(?:一下)?|我?记错了)[，,:： ]*")
LIKE = re.compile(r"^我(?:最|很)?喜欢(?:的是)?([^，。,！？?!]{1,28})[。！! ]*$")
MOVEMENT = re.compile(
    r"^(?:我|刚刚|刚才|刚|又|后来|再|已经|现在|然后)*把(?:我的)?([^，。！？?,]{1,12}?)(?:放在|放到|挪到|移到|搬到|留在|收进|放进)了?([^，。！？?,]{1,25}?)(?:了)?[。！! ]*$"
)
CHANGE = re.compile(
    r"^(?:好吧[，, ]*)?(?:换(?:个|一下)?(?:话题|主题)|说点别的|聊点别的|不聊这个了|先不说这个了)[，,。！!：: ]*"
)
DENY = re.compile(
    r"^(?:我(?:并没有|没有|可没有|没这么说|哪有|才没有|没说过)|并没有|才不是|不是这样的|没这回事|你误会了|你说错了|不对|你搞错了)[的呢啊呀吧嘛哦啦了 ？！!?.。]*$"
)
QUESTION = re.compile(
    r"^(?:[？?]+|为(?:什么|啥)(?:这样说|这么说|啊|呢)?[？?]*|你什么意思[？?]*|啥意思[？?]*)$"
)
LISTEN = re.compile("听我说|听我讲|听我聊|别给.*建议|不想.*建议|只想.*陪|不想一个人")
REFERENCE = re.compile(r"^(?:它|那它|那现|现在|我去|去哪|刚才).{0,9}(?:找|哪|什么地方)")


def relocation(text, users):
    """A movement with one unambiguous antecedent in a contiguous topic."""
    moved = MOVEMENT.fullmatch(text)
    if not moved or moved[1] != "它":
        return None
    for u in reversed(users):
        earlier = MOVEMENT.fullmatch(u)
        if earlier and earlier[1] != "它":
            return earlier[1], moved[2]
        if not REFERENCE.search(u):
            break
    return None


def prior_preference(text, users):
    if not CORRECTION.match(text) or not LIKE.fullmatch(CORRECTION.sub("", text)):
        return None
    if users:
        old = CORRECTION.sub("", users[-1]).strip("。！! ")
        if LIKE.fullmatch(old):
            return old
    return None


def subject_boundary(messages):
    """Keep the new topic but discard prior dialogue on either side of a reset."""
    for i in range(len(messages) - 1, -1, -1):
        m = messages[i]
        if m["role"] != "user":
            continue
        match = CHANGE.match(m["content"])
        if not match:
            continue
        tail = m["content"][match.end() :].strip()
        if tail:
            return [dict(role="user", content=tail), *messages[i + 1 :]]
        if i < len(messages) - 1:
            return messages[i + 2 :]
        break
    return messages


COMPANY = re.compile(
    "独处|(?:想|要|愿意|喜欢)(?:自己)?一个人(?:静|待|呆|[。！! ]|$)|自己待|想.*陪|别.*陪|陪我一会"
)
PAIR = re.compile(r"^[\w·]{1,8}(?:想|要|打算).+[，,。]我(?:想|要|打算).+")
EVIDENCE = re.compile(
    r"为什么(?:会)?(?:这么|这样)|为啥(?:这么|这样)|凭什么|怎么(?:判断|知道|得出)|怎么会觉得|为什么.*(?:认为|觉得)|依据"
)
FOLLOW = re.compile(r"把它|换个说法|换种说法|不聊|不说这个|那我呢|^我呢|谁想|谁要")
ADVICE = re.compile(
    r"^(?:(?:今天|明天|最近|我|想|打算|学习|学|练习|练|开始|准备|要)+)([^，,。！？?]{1,14})[，,。](?:应该)?(?:怎么|如何)(?:开始|入门)[呢呀啊？?]*$"
)


def dialogue_input(messages):
    """Choose weights and the relevant context, without supplying an answer."""
    q = messages[-1]["content"]
    users = [m["content"] for m in messages if m["role"] == "user"]
    single = messages[-1:]
    if PAIR.match(q):
        return True, single
    if COMPANY.search(q) and not re.search("为什么|什么是|什么意思", q):
        return True, single
    if len(users) < 2:
        return False, messages
    if CORRECTION.match(q) and LIKE.fullmatch(CORRECTION.sub("", q)):
        return False, [dict(role="user", content=CORRECTION.sub("", q).replace("喜欢的是", "喜欢", 1))]
    if DENY.fullmatch(q):
        return True, messages[-3:]
    if LISTEN.search(q) or CORRECTION.match(q) or EVIDENCE.search(q):
        return True, messages
    if QUESTION.fullmatch(q) and (
        DENY.fullmatch(users[-2])
        or re.search("^你(?:就是|做事|太|一定|肯定|真|很|在|有点|总|是)", messages[-2]["content"])
    ):
        return True, messages
    if DENY.fullmatch(users[-2]):
        return False, messages[-3:]
    if len(users) > 2 and DENY.fullmatch(users[-3]) and re.search("为啥|为何|原因|为什么", q):
        return False, messages[-3:]
    tip = ADVICE.fullmatch(q)
    if tip and len(tip[1]) > 1 and tip[1] not in ("这个", "那个", "它们"):
        return False, [dict(role="user", content=f"怎么开始{tip[1]}呢？")]
    return bool(FOLLOW.search(q) or REFERENCE.search(q) or LISTEN.search(users[-2])), messages

"""Contrast direction, time, scope, participant role and semantic boundaries.

Every example is generated before the model is called. No test material is
read. The same batches are used in the aligned and permuted experiments.
"""

from .path_fit import lesson, pick, suffix
from .spoken_fit import draw


def scene(r):
    env = draw(r, ["ABXYLMJKPNGT"])
    a, b, x, y, l, m, j, k, p, f, g, t = (env[h] for h in "ABXYLMJKPNGT")

    def choose(text):
        return pick(r, text)

    def long(w):
        return choose("||蓝色|新|小|大|旧|临时|备用|超轻|防水|老式|红色|二手") + w

    def place(w):
        return w + choose("||||里|外|附近|门口|旁边|对面|西边|楼下|那一带")

    def resolve(w):
        return choose("||||那套|那把|一袋|这份|那包|那件|那一份|那盒|那本|那一对|那块") + w

    l, m = place(l), place(m)
    if r.randrange(2):
        x = long(x)
    if r.randrange(2):
        x = resolve(x)
    if r.randrange(4) == 0:
        a = choose(
            "旅人|侍卫|老板|记者|诗人|医生|作家|律师|店长|骑手|厨师|邮差|画师|老师|队长|老板娘|船长|领队|歌手|魔术师"
        )
    if r.randrange(3) == 0:
        j = choose("去|试一试|学习|参加|体验|去学|练习|试着|学学") + j
    loc = choose("在|放在|被放在|摆在|搁在|藏在|留在|收在|存放在|就在|还在")
    expr = choose("心里|当时|今天|自己|眼下|目前|这会儿|刚刚|最近|现在|||")
    how = choose(
        "心情怎么样|现在感受怎样|啥心情|是什么感受|心里怎么样|状态如何|有什么情绪|是什么情绪|心里感觉咋样|现在感觉怎么样|情绪呢"
    )
    say = choose("说|认为|跟我讲|透露|提到|告诉我|说过|曾经说|和我讲|跟大家说")
    accept = choose("拿走|签收|保管|接管|接到|取走|收下|领取|拿到|收到|接收|接过|领走|照看|取回|接手")
    wish = choose("想要|想|打算|准备|考虑|想去|决定|计划|有意|希望|想尝试|决定去")
    near = choose("那会儿|今天|刚刚|前两天|之前|当时|这几天|后来|昨天|刚才||")
    shade = choose("蛮|挺|比较|特别|很|有点|有些|好|相当|非常|格外|十分||")
    connector = choose("，|；|。|，而|，不过|，但|，可是|，至于|，还有|，然而")
    w = choose("哪里|什么地方|哪个位置|哪儿|何处|哪边")
    category = r.randrange(17)
    before = choose(
        "|||聊了半天，|我之前跟你说过，|刚想起来一件事，|那天见面的时候，|收工之后，|在路上，|昨天回家时，|中午吃饭时，|回来的时候，|上车前，|问了一圈以后，|别记岔了，|有件事我还没说。|最近发生了不少事。|刚才闲聊的时候，"
    )

    def write(text, field, sub, value, condition="", second=None):
        row = ((field, sub, condition, value),)
        if second:
            row += (second,)
        return (before + choose(text) + choose("|||。|呢|了|！|来着|的。|啊"), row), ()

    def ask(text, field, subject, steps, condition=""):
        start = choose(
            "||||话说，|问个事，|顺便问问，|我刚才走神了，|能回想起来吗，|按照以前说的，|你帮我想想，|我只想知道，|先不说别的，"
        )
        return (start + choose(text) + suffix(r), ((field, subject, condition, ""),)), tuple(steps)

    if category == 0:
        return write(
            f"{x}{loc}{l}{connector}{y}{loc}{m}|{l}有{x}{connector}{m}有{y}|我把{x}放在{l}了，{y}则{loc}{m}",
            "where",
            x,
            l,
            second=("where", y, "", m),
        )
    if category == 1:
        return write(
            f"{b}{say}{x}{loc}{m}，我去看时发现其实在{l}|我从{m}取走了{x}，后来放到了{l}|{x}原先{loc}{m}，我已经拿到{l}了|{x}不在{m}，实地看过了，现在在{l}|{x}最后在{l}找到，之前说在{m}，记错了",
            "where",
            x,
            l,
        )
    if category == 2:
        return write(
            f"{x}{loc}{l}|{x}我放{l}了|我把{x}放在{l}|{l}摆着我的{x}|我在{l}找到{x}了|{x}的位置变成了{l}|{l}那边放着{x}",
            "where",
            x,
            l,
        )
    if category == 3:
        return write(
            f"{a}{say}{x}{loc}{l}{connector}{b}{say}{x}{loc}{m}|{a}{say}{x}{loc}{l}，{b}却{say}{x}{loc}{m}",
            "heard",
            x,
            a,
            l,
            second=("heard", x, m, b),
        )
    if category == 4:
        return write(
            f"我是听{a}{say}{x}{loc}{l}的|{a}{say}，{x}{loc}{l}|有个说法是{x}{loc}{l}，最早是{a}提的|关于{x}{loc}{l}的事，消息来自{a}|{a}{say}过{x}{loc}{l}",
            "heard",
            x,
            a,
            l,
        )
    if category == 5:
        return write(
            f"{a}{near}{accept}了{x}|{b}把{x}交到{a}手里|{x}是{a}替我{accept}的|我当时不在，{a}帮忙{accept}了{x}|{b}的{x}最后是由{a}{accept}的|{x}给{a}了，{b}没有拿|{a}从{b}那儿{accept}了{x}|帮我{accept}{x}的是{a}|{x}呢，交给{a}了|{x}让{a}拿走了|{a}帮我{accept}了{x}",
            "parcel",
            x,
            a,
        )
    if category == 6:
        return write(
            f"{a}{expr}{shade}{f}|{a}{say}自己{expr}{shade}{f}|{a}说{expr}有点{f}，我倒是{shade}{g}|我{expr}{shade}{g}，可{a}表示{shade}{f}|我{near}{shade}{g}{connector}{a}{expr}{shade}{f}|{a}听到以后挺{f}的，我倒{shade}{g}|{a}看起来{shade}{f}|见到{a}时，听他说心里{shade}{f}|{a}的情绪是{f}",
            "emotion",
            a,
            f,
        )
    if category == 7:
        return write(
            f"{a}{near}{shade}{f}{connector}{b}{expr}{shade}{g}|{a}{say}自己很{f}，{b}却说{shade}{g}",
            "emotion",
            a,
            f,
            second=("emotion", b, "", g),
        )
    if category == 8:
        return write(
            f"故事里你扮演{a}|这回轮到你当{a}|咱们来演一场吧，你来演{a}，我当{b}|这场戏我扮{b}，请你演{a}|剧中{a}是你，{b}是我|扮{a}的是你，{b}我来|我给你分配的角色是{a}|你拿到了{a}这个角色",
            "scene",
            "",
            a,
        )
    if category == 9:
        return write(
            f"{a}{near}{wish}{j}|{b}没时间，{a}倒是{wish}{j}|有{j}这个想法的是{a}|想{j}的是{a}|{a}{say}自己{wish}{j}|{b}不想{k}，{a}倒是说{wish}{j}|{a}{wish}{j}，但还没开始|我问谁想{j}，{a}表示愿意",
            "intention",
            j,
            a,
        )
    if category == 10:
        return write(
            f"一有空我就爱{j}|我{near}最喜欢{j}了|最喜欢做的事我会选{j}|说起兴趣，我爱{j}|我最想做的就是{j}|我最热衷的是{j}|一有时间我都乐意{j}|{b}爱{k}{connector}我就喜欢{j}|{j}是我最喜欢的活动，{k}是{b}的最爱",
            "preference",
            "",
            j,
        )
    if category == 11:
        return write(
            f"{t}我吃了点{p}|{t}本来打算吃别的，结果吃了{p}|我吃的{p}，就在{t}|我{t}吃的东西叫{p}|{t}实际吃的是{p}|{t}我点了份{p}|{t}那餐我吃过{p}",
            "meal",
            t,
            p,
        )
    if category == 12:
        if r.randrange(2):
            target = choose(
                f"帮我{accept}{x}的那位|{accept}了{x}的人|负责{accept}{x}的那个人|最后{accept}了{x}的朋友|{x}的接收人"
            )
            field, sub = "parcel", x
        else:
            target = choose(f"想{j}的那个人|{wish}{j}的那位|说想{j}的人|有{j}计划的朋友")
            field, sub = "intention", j
        if r.randrange(2):
            return ask(
                f"{target}，{how}|{target}{expr}{how}|你知道{target}的{how}", field, sub, ("emotion",)
            )
        return ask(f"{target}{expr}在{w}|去{w}能碰见{target}|{target}，人在哪", field, sub, ("where",))
    if category == 13:
        return ask(
            f"{say}{x}{loc}{l}的那个人{how}|{say}{x}{loc}{l}的人{near}{how}|告诉我{x}{loc}{l}的那位，{how}",
            "heard",
            x,
            ("emotion",),
            l,
        )
    if category == 14:
        return ask(
            f"装{x}的东西放{w}了|{x}的收纳容器在{w}|装着{x}的那个包，现在在{w}|装着{x}的容器是放在哪间屋",
            "where",
            x,
            ("where",),
        )
    if category == 15:
        activity = choose(
            "我平常最喜欢的活动|我最喜欢做的事|我最热衷的事|我最爱的那个项目|我喜欢的那项活动|我的爱好"
        )
        return ask(
            f"有人{wish}做{activity}，那个人{how}|{wish}试试{activity}的人{how}|{wish}做{activity}的朋友，{how}",
            "preference",
            "",
            ("intention", "emotion"),
        )
    return ask(
        f"{t}吃的那个东西，剩下的放{w}了|{t}我吃过的食物现在在{w}|我{t}吃的东西搁哪了",
        "meal",
        t,
        ("where",),
    )


def batch(data, r, step, seed):
    prior = lesson(r, data, step, seed)
    mixed = [scene(r) for _ in range(24)]
    # A few deliberately embedded assertions have uncertain or fictional scope.
    for row, path in mixed[:4]:
        text, labels = row
        if path or not labels or not labels[0][-1]:
            continue
        s = pick(
            r,
            f"如果“{text}”只是个假设呢？|我没有说过“{text}”。|把这句改写一遍：“{text}”|有人说“{text}”，我不确定。|例句是：{text}，别把它当真。",
        )
        mixed.append(((s, ()), ()))
    return mixed + r.sample(prior[:16], 5) + r.sample(prior[16:28], 5) + r.sample(prior[28:], 8)

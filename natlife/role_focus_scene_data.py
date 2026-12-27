"""Situational questions and role-swapped argument supervision. Training only."""

from dataclasses import dataclass

from .role_description_data import sample as ordinary
from .role_focus_data import VERBS
from .role_focus_frame_data import request
from .role_focus_scene import FIELDS, POV


@dataclass(frozen=True)
class Row:
    text: str
    move: str
    labels: tuple
    voices: tuple
    size: str


def compose(move, pieces, size="none"):
    text, labels, voices = "", [], []
    for piece in pieces:
        if isinstance(piece, str):
            content, tag, side = piece, 0, 0
        else:
            content = piece[1]
            tag = FIELDS.index(piece[0]) + 1
            side = POV.index(piece[2]) if len(piece) == 3 else 0
        text += content
        labels += [tag] * len(content)
        voices += [side] * len(content)
    return Row(text, move, tuple(labels), tuple(voices), size)


def quoted(r, text):
    """Vary speaker, quotation marks, embedding position and presentation task independently."""

    def p(s):
        return r.choice(s.split("|"))

    speaker = p("我|你|她|他|老师|同事|小孩|同学|有个人|有人|别人|哥哥|朋友|我旁边的人|他们|故事里有人")
    command = p("复述|翻译|照读|念|背|写|抄|模仿|重复|分析|转述|记录|解释|听|改写")
    prefix = r.choice(
        (
            speaker
            + p("刚才|昨天|当时|上次|原来|其实|也|曾经|还在|刚|")
            + p("说|问|讲|问道|提到|说了|告诉我|说过|写下|念了|在转述|举了个例子|说的是|想知道"),
            p("你能|你能不能|请你|请|能不能|你帮我|让他|先|照样|替我|帮我|麻烦你|只要|请别|不用回答，")
            + command
            + p("||一遍|一下|这句|这段话|原文|这句话|给我听|下面一段|这句台词|下列句子"),
            p("我|我刚刚|我刚才|她|我这边|他们|现在我|他|这|这次我")
            + p("不过是|只是|仅仅是|是在|只是在|就是|仅在|想|要|刚刚在|在|只想")
            + p(
                "引用|重复|转达|照抄|举例|复述|转述|举个例子|开玩笑|打个比方|读台词|传话|念原文|学他说话|翻译|打比方|朗读"
            ),
            p(
                "别当真|不要照做|这是例句|上一篇写着|原话是|话是这样说的|替我念|下面是台词|我没说|我可没讲过|我不是说|不要误会|比方说|举个例子|如果有人说|假如我说|比如|打个比方|听说|我听见"
            ),
        )
    )
    suffix = p(
        "是原话|怎么翻译|是什么意思|这句话怎么理解|这个句子通顺吗|写得对吗|只是个例子|是他的话|是台词|帮我重复一遍|说的是谁|我只是举例|是在复述|这句是引用|这是别人的话|这是原句|是开玩笑的"
    )
    left, right = r.choice(
        (("", ""), ("", ""), ("", ""), ("“", "”"), ("‘", "’"), ("「", "」"), ('"', '"'))
    )
    content = left + text + right
    if r.random() < 0.18:
        return content + p("|。|，| ") + suffix + p("||。|？")
    return prefix + p("||，|，|：|：| |说：") + content + p("||||。|这句话|这句|可以吗|这段话|什么意思")


def pair(r):
    def p(s):
        return r.choice(s.split("|"))

    def person():
        word = p(
            "我|我|我|我|我|你|你|她|她|他|他|它|他们|她们|小家伙|小猫|小狗|妹妹|同学|姐姐|爸爸|阿姨|小朋友|弟弟|那位客人|我朋友|我弟|店主|船长|骑士|小熊|小安|阿航|妈妈|客人|小鸟|哥哥|叔叔|其他人|小叶"
        )
        if r.random() < 0.23:
            word = p("沈|周|小|林|罗|老|夏|裴|胡|阿|洪|吴|章") + (
                p("晨|轩|语|茉|年|六月|三|秋|江|云|楚|风|川|澜|一凡|理|驰|新雨")
                if r.random() < 0.45
                else chr(r.randint(0x4E00, 0x9FA5))
            )
        return word, {"我": "你", "你": "我"}.get(word, "copy")

    a, b = person(), person()
    while a == b:
        b = person()
    beginning = p(
        "||||||其实|刚才|刚刚|等一下，|那个，|这回|我说的是|你听错了，|说清楚啊，|我提醒你，|注意，|不对，"
    )
    if r.random() < 0.27:
        beginning = (
            p("|||不是，|等会儿，|喂，|等等，|哎，")
            + p("|你|我|刚才|你刚才|你是不是|你怎么|你又|把顺序|好像|咱俩")
            + p(
                "说错|理解反|记错|弄错|弄颠倒|理解错|认反|说颠倒|搞混|搞错|猜错|听反|弄反|讲反|说反|记反|听错|弄混"
            )
            + p("了|啦|了吧|了呀|了啊|了哦|喽")
            + p("，|，|！|。| ")
        )
    end = p("|||||。|！|啊|呀|呢|啊。|啦|哦|了|罢了|才对")
    link = p("，|，|，|，但|，而|，可|，其实|，不过|，可是|，倒是|，换成|。|；| |，只有|，反而是")
    want = p(
        "想吃|想吃点|想吃一口|想试试|想尝尝|想拿|想要|想尝|要吃|想来|想分|想要吃|想要拿|想吃一点点|愿意吃|要分|很想尝|还想要|也想拿|也要|需要|想得到|想吃点儿|愿意拿|想留|想要这个|想尝点"
    )
    value = p("|||||一些|一小口|一块|一小份|一点|一份|少许|一口|这个|一丁点|一片|一杯|点儿|这份")
    negative = p(
        "不想|不想吃|不要|不想要|不打算吃|不吃|没有要|没说要|不需要|不想尝|不愿意|不太想吃|不想拿|不用|不想分|没想吃|不想试|才不要|没胃口|已经饱了|没打算要|不准备吃|不吃了|不用给|不拿|不喜欢|吃不下|不饿|也不要|并不想要"
    )
    order = r.random() < 0.5
    kind = r.random()
    if kind < 0.105:
        return compose(
            "pass",
            [
                beginning,
                a[0],
                p("想去|想买|想演|想看|不在|看到了|很可爱|喜欢跑步|明天来|去了学校|明天要来|没问题"),
                link,
                b[0],
                p("不想|不去|不需要|也不要|不想去|也没见到|要回家|不喜欢"),
                end,
            ],
        )

    def adverb():
        return p(
            "||||||||||||||才|倒|倒是|就|却|却|其实|还|反而|可|可还|确实|真的|可能|很|偏|也|还是|倒还|偏偏|其实也|反倒|根本|现在|明明"
        )

    pos = [("recipient", *a), adverb(), ("predicate", want + value)]
    neg = [("decliner", *b), adverb(), negative]
    line = compose(
        "contrast", [beginning, *(pos if order else neg), link, *(neg if order else pos), end]
    )
    if kind < 0.42:
        return compose("pass", [quoted(r, line.text)])
    return line


def resize(r):
    def p(s):
        return r.choice(s.split("|"))

    size = r.choice(("small", "large"))
    term, other = ("小", "大") if size == "small" else ("大", "小")
    unit = ("unit", p("块|口|片|份|块|块|口|勺|碗|杯|块儿|片儿|角|条|团|颗|段|撮"))
    lead = p(
        "||||好吧，|我说|不对，|不是啦，|那就|我其实|麻烦|给我换下，|等等，|我说的是|我刚才说的是|不用这样，|拜托，"
    )
    pos = [
        p(
            "我要|我想要|给我来|我宁可要|我想换|还是要|只要|换成|就要|给我换|给我|请给我|我只要|我说要|我想拿|我选|再|改成|我想分|给我挑|我喜欢|我想要个"
        ),
        p("||再|稍微|稍|比较|更|个"),
        ("size", term),
        p("一点|点|一些|一点的|点儿的|点的|些的|一丁点|些|一点儿|一些的|一点儿的|点儿"),
    ]
    neg = [
        p(
            "我不要|不是要|不是|我才不要|不必给|不要|用不着|没说要|不是那么|没必要|并非要|不想要|别给我|并不需要|不是拿|我不想吃|别来|不用给我"
        ),
        p("||那么|那么|这样|这么|这么|那么的|那么老|老|太"),
        other,
        p("一|一||的|的一"),
        unit,
    ]
    left = r.random() < 0.5
    if r.random() < 0.21:
        neg = [p("||一|这一|那一"), unit, p("太|有点太|也太|看着太|似乎太|真的太"), other, p("||了|啦")]
        left = False
    return compose(
        "resize",
        [
            lead,
            *(pos if left else neg),
            p("，|，|，|。|；|，可|，我说|，刚才"),
            *(neg if left else pos),
            p("|||吧|。|好吗|啊|啦|了|行吗|行不行|好么|！"),
        ],
        size,
    )


def sample(r):
    """Include short spoken forms with matched positive and reported contexts."""
    if r.random() < 0.705:
        return expanded(r)

    def p(s):
        return r.choice(s.split("|"))

    kind = p("role|role|object|requested|requested|recipient|decliner|contrast|contrast|contrast|pass")
    lead = p("|||||||||所以|那|那么|嗯，|好，|话说|请问|告诉我|刚刚|刚才|你说|到底|最初|这次|现在")
    end = p("||||。|？|呢|啊|呀|呀？|呢？|来着|来着？|啊？|吗|了|了？|哦|嘞")
    who = p("谁|谁|谁|哪个|谁呀|哪位|哪一个|哪个人|哪一位")
    what = p("啥|什么|啥|什么|哪个|什么东西|哪一样|哪样|什么呀")
    when = p("||||刚|还|刚刚|刚才|那会儿|一开始|上回|原来|现在|先前")
    if kind == "role":
        subject = p("你|你|你|你|你|你刚刚|你正在|现在你|你这次|你到底|你这回|戏里你|你又|你之前")
        job = p("演|扮|扮演|在演|饰演|装|扮作|当|在扮|出演|演|扮演")
        target = r.choice(
            (who, what, p("哪位人物|啥动物|什么人物|哪个角色|什么人|什么角色|哪种动物|啥角色|什么动物"))
        )
        phrase = subject + when + job + p("|||||的是|的是|的|的是个|着|成|的是哪种") + target
    elif kind == "object":
        phrase = (
            p("你|你|你在|你手上|你正|手中|你手里|你怀里|怀中|嘴里|手里")
            + p("捧|护|拿|端|带|藏|守|拎|举|叼|照看|看守|看管|放|抓|抱|捏|盯|握")
            + p("着|的|的是|着的是|的是|的|着的|的叫|了|了个")
            + what
        )
    elif kind == "requested":
        phrase = (
            p("我|我|我|我|我俩|我当时|我本来")
            + when
            + p("问你|找你|向你|跟你|管你|从你这儿||")
            + p("要|要|拿|讨|要吃|要尝|要拿|想要|想吃|想尝|想拿|要你给")
            + p("||||了|过|过的|的|的是|的是|的是个")
            + what
        )
    elif kind in ("decliner", "recipient"):
        want = p(
            "想要|要|想尝|要吃|想拿|想尝尝|想吃|要拿|要分|想吃点|要尝尝|想分|想尝一口|想吃一点|想吃|要一口|愿意吃|想尝一尝|想分一点"
        )
        refuse = p(
            "不要|没要|不吃|不愿意|不要了|不想要|没胃口|不想拿|不愿意吃|不想吃|说不要|不饿|不肯吃|不吃了|不想分|不想尝|不想要了|拒绝"
        )
        action = want if kind == "recipient" else refuse
        claim = p("||||||说|说自己|说他|说她|跟你说|刚刚说|刚说|表示")
        if r.random() < 0.63:
            phrase = p("|||是|是|又是|最后是|确实是|到底是") + who + claim + action
        else:
            phrase = (
                p("|||说|那位说|刚才说|说自己|那个说")
                + action
                + p("的是|的人是|的那个是|的到底是|的是|的是")
                + who
            )
    elif kind == "contrast":

        def party():
            word = p(
                "我|我|我|你|你|他|她|她|他|它|他们|大家|姐姐|哥哥|弟弟|妈妈|客人|那个人|小熊|小孩|小鸟|小安|小雨|阿辰|林轩"
            )
            return word, {"我": "你", "你": "我"}.get(word, "copy")

        a, b = party(), party()
        while b == a:
            b = party()
        yes = [
            ("recipient", *a),
            p("|||||||却|倒|才|倒是|还是|真|也|特别"),
            (
                "predicate",
                p(
                    "想尝|想拿|想试|想分|想吃|想要|要|要吃|要拿|很想吃|想来|需要|要尝|想尝尝|想吃点|想要吃"
                )
                + p("||||点|点儿|一些|一口|一点|一块|少许|一小口|一份|一点儿|一片"),
            ),
        ]
        no = [
            ("decliner", *b),
            p("||||||||却|可|也|反而|才|就"),
            p(
                "不要|不想|不吃|不想吃|不想要|不要了|吃不下|不饿|没胃口|一点也不想|不需要|拒绝|不拿|不想拿|不打算吃|不吃了|已经饱了|不愿意"
            ),
        ]
        if r.random() < 0.5:
            yes, no = no, yes
        head = p(
            "|||||||不对，|不是，|反啦，|不对呀，|不是啊，|不是那样，|才不是，|我弄错了，|我没讲清楚，|别弄混，|我记错了，|说反了，|你搞反了，|弄反啦，|听我说，|不是这个意思，|正确的是，"
        )
        row = compose(
            kind, [head, *yes, p("，|，|，|；|。|  |，而|，但|，可|，只有|，却是|，倒是"), *no, end]
        )
        return compose("pass", [quoted(r, row.text)]) if r.random() < 0.26 else row
    else:
        phrase = p(
            "你说什么|他想吃什么|她不想要什么|我叫什么|我说啥|你觉得呢|你今天吃什么|谁说的|你还好吗|为什么不吃|我演个啥|谁在叫我|我现在是谁|你说的是谁|我吃什么了|我准备演谁|你说了啥|你要干嘛|你打算吃啥|你吃了吗|她喜欢什么|你看我像谁|你叫啥|你要演吗|扮演一下|你想怎么演|谁说你想吃了|谁让你拿了|我说要演什么|我说什么了|她昨天扮演谁|你想吃啥|这剧讲了什么"
        )
    line = lead + phrase + end
    if kind != "pass" and r.random() < 0.24:
        return compose("pass", [quoted(r, line)])
    return compose(kind, [line])


def expanded(r):
    def p(s):
        return r.choice(s.split("|"))

    x = r.random()
    if x < 0.275:
        return pair(r)
    if x < 0.38:
        row = resize(r)
        return compose("pass", [quoted(r, row.text)]) if r.random() < 0.18 else row
    if x < 0.49:
        if r.random() < 0.5:
            row = ordinary(r)
            return compose("role" if row.kind == "who" else "pass", [row.text])
        return compose("pass", [request(r).text])
    lead = p(
        "|||||那|我想问下|告诉我|喂，|你知道|你记不记得|还记得|你还记得|你能告诉我|那我问你|问你个问题，|所以说|我想确认|想起来了吗，|请问|那你说|快说说|说一下|我想知道|到底"
    )
    when = p(
        "|||||刚才|现在|方才|刚刚|这会儿|刚刚那轮|昨天|刚进场时|之前|我刚才说的|戏里|刚才戏里|当时|前头|刚开始|上场时|上一句里|在故事中|这轮|这次|这一次|这回|今天|最初|一开始|开演时|这场戏里|刚|上回|上次|前面"
    )
    end = p("||||？|。|！|?|呀|吗|呗|啊|来着|来着呢|呀？|吗？|啊？|呢？|啦|嘛|呢")
    what = p(
        "什么|什么|什么呀|啥|啥东西|什么东西|哪样|哪一个|哪样东西|哪个|哪件东西|哪一种|什么物品|什么吃的|哪个东西"
    )
    who = p("谁|哪一个人|哪一位|哪个人|哪个|谁啊|谁呀|哪位|哪一个|哪方|哪个角色")
    v = r.choice(VERBS)
    v = r.choice(
        (
            v,
            v,
            p(
                "抱|捧|看守|护|拿|端|举|抓|守护|握|叼|带|捏|摸|扶|保管|照看|保卫|看|拿着|藏|看着|拎|牵|盯|拿了|携带|抱了|捧在手里|藏在身后"
            ),
        )
    )
    kind = r.choice(
        (
            "object",
            "object",
            "object",
            "requested",
            "requested",
            "role",
            "role",
            "recipient",
            "recipient",
            "decliner",
            "place",
            "action",
            "quantity",
            "pass",
            "pass",
        )
    )
    if kind == "object":
        phrase = r.choice(
            (
                p("你|你|你们|小猫|那只猫|这位骑士|你手上|你手里|手里|你怀里|你的角色")
                + p("||一直|还在|正|在|正在")
                + v
                + p("的|的|着的|的是|的是|的是|着的是|的是个|了个|了|")
                + what,
                p("你|你手里|你手上|你怀里|你嘴里|你身边|你边上|你手边|你旁边|你面前|你那里|角色手里")
                + p(
                    "抱着的东西是|有什么|现在有|是|拿了|是什么|的是|有个|那个是|那份是|那样东西叫|这玩意是|放的是"
                )
                + what,
                p(
                    "那件道具是|道具到底是|这是个|你手里的道具是|那件东西叫|这个东西是|你面前摆着的叫|那是什么|那件物品叫|开场道具是|你要看管的东西叫|刚才出现的物品是"
                )
                + what,
            )
        )
    elif kind == "requested":
        phrase = (
            p("我|我|我|我跟你|我找你|咱们|我问你|我向你|我让你|我从你那儿|找你|我对你说我|我开口")
            + p("|||刚刚|刚才|刚|刚|刚刚才|前头|当时|现在|之前|最初|原来|方才|一开始")
            + p(
                "要|想要|讨|问你要|找你要|请求|拿|要拿|想尝|要尝|想吃|想分|想拿|要吃|想试|想尝尝|叫你给我|向你要|要你给|让你分|叫你分给我|要你留|找你讨|跟你要"
            )
            + p("的|的|的是|的是|的是|的是个|过|过的|了|||")
            + what
        )
    elif kind == "role":
        subject = p(
            "你|你|你|你自己|你在戏中|戏里你|你现在|你刚才|你这次|你开场时|你现在还|你这会儿|你到底|这场你"
        )
        cast = p(
            "扮演|演|扮|出演|装扮成|还演|在演|扮|饰演|扮成|装成|装作|扮作|在扮演|演|扮演|当|演成|还扮演"
        )
        relation = p(
            "|||的|的|的是|的是|的是|的角色是|那位是|的那位是|的角色到底是|的究竟是|的是个|的是一只|成了"
        )
        phrase = (
            subject
            + cast
            + relation
            + r.choice(
                (
                    who,
                    p(
                        "什么|啥|什么人|什么动物|什么身份|什么角色|哪种角色|哪种动物|什么样的角色|哪个角色|啥角色|什么小动物|什么人设|哪一类动物"
                    ),
                )
            )
        )
        if r.random() < 0.15:
            phrase = p("你是|你现在是|你刚才是|你的角色是|你的身份是|你在戏里是") + p(
                "谁|哪一位|什么角色|什么身份|哪种角色|哪个角色|什么动物|什么人"
            )
    elif kind in ("recipient", "decliner"):
        action = (
            p(
                "想吃|想尝|想尝一口|说想要|要吃|愿意吃|要拿|说要|要尝尝|想分一点|想要|想吃点|要一口|要一份|想拿|想来一点|想试试|最想吃|想要这份|要分一块"
            )
            if kind == "recipient"
            else p(
                "不想吃|拒绝了|不愿意吃|说不要|说不吃|不想要|不需要|不打算拿|不吃|不要|拒绝|没有想吃|不肯吃|没说要|说不想要|说自己不吃|不想拿|没要"
            )
        )
        claim = p(
            "||||||说|说过|表示|刚说|跟你说|刚刚说|说自己|说他|说她|表示自己|说他自己|说她自己|曾经说|先说"
        )
        phrase = r.choice(
            (
                p("||是|到底是|刚才是|你记得是") + who + claim + action + p("|||了|的|这个|这些"),
                p("|||那位|说|那个说|刚才说")
                + action
                + p("的是|的是|的那个人是|的究竟是|的人是|的那个是|的又是|的是哪位")
                + who,
            )
        )
    elif kind == "place":
        phrase = (
            p("你|你刚才|你这会儿|那只猫|你现在|角色|小骑士|你开场时")
            + p("站在|躲在|蹲在|在|在哪里|坐在|出现于|跑到|待在|守在|跑到|趴在|站到了")
            + p("什么地方|哪儿|哪|哪里|哪个地方|哪个位置|哪一边|什么位置")
        )
    elif kind == "action":
        phrase = p("你|你现在|你刚才|你在戏里|这个角色|小猫|骑士|那只猫") + p(
            "做了什么动作|在做啥|干嘛呢|正在做什么|是什么动作|在干什么|做了什么|要做什么动作|在忙什么|的动作是什么|一直在干嘛|在干嘛"
        )
    elif kind == "quantity":
        phrase = p("我|我刚才|你给我|我说|我当时|你准备给我|最开始我|你要给我|我找你|我提出") + p(
            "要了多少|要多大|要多大块|想吃多少|要的份量呢|要的量是多少|要几口|要几块|要的是多大一份|说的是大块还是小块|是要多少|要的是多大|想要多少"
        )
    else:
        phrase = p(
            "你说了什么|我刚说什么|怎么又不说话|你在说什么|你是什么意思|你要什么|你喜欢什么|你叫什么名字|谁在说话|他想表达什么|我喜欢什么|你吃了什么|为什么不让我吃|你接下来要干什么|你还记得我的名字吗|我今天吃的什么|我在说什么|我是什么角色|我演的谁|我是谁|你昨天干了什么|你还好吗|你能表演一下吗|我们吃什么|我举个例子|你能不能再提一遍|你可以叫我什么|你到底叫什么|谁让你干这个了|你想对我说什么|你觉得我是什么人|你想问谁|你刚才说了啥|他说的啥|我们之前在聊什么|你还记得我吗"
        )
    text = lead + when + phrase + end
    if kind != "pass" and r.random() < 0.24:
        return compose("pass", [quoted(r, text)])
    return compose(kind, [text])

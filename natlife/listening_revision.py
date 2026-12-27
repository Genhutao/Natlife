"""Contrast an actual retraction with an attributed or quoted one.

The same event can be withdrawn, clarified, or kept. Scope and listening
receive different supervision over the same generated scenes.
"""

from random import Random

from .listening_course import Example, pick
from .utterance_scope_course import compose


def sample(r):
    def p(s):
        return pick(r, s)

    pause = p("，|。|，|，| |……|，嗯，|。其实|；|")
    ending = p("|||||。|……|吧|哦|哈|呢|！|了|呀|。真的。")
    lead = p(
        "|||对了|还有件事|等一下|我得承认|说实在的|我得澄清一下|老实说|说起来|其实|不好意思|对不起|算啦|先等等|别急啊|嗯|说真的"
    )
    lead += pause if lead else ""
    when = p(
        "先前的|前边的|刚才讲的|前面的|之前说的|上头那|上述的|方才讲的|之前那|之前的|我说的|前头说的|刚才那|上边的|前面讲的|我刚才说的|上面的|刚刚的|刚刚讲的|刚才的|刚讲的|这|那|刚才说的这"
    )
    item = p(
        "段|一段|些话|段话|事|些事|事儿|一出|些事情|故事|件事|个故事|点事|段经历|一整段|个事|番话|条消息|一通|段故事"
    )
    obj = when + item
    retract = p(
        "作废|别当真|别当真的|当我没说过|我都撤回|不作数|不能算数|都撤回|不算数|撤销|撤回|取消|全收回|不算|算我没说|收回|都不算了|全作废|别信|算我胡说|我收回|忽略掉"
    )
    fake = (
        p("都是|其实是|全是|就是|只是|纯粹是|那是|是|根本就是|本来就是|全都是")
        + p("我|我自己|我")
        + p(
            "虚构的|捏造的|瞎编的|瞎扯的|胡编的|随口说的|虚构出来的|临时编的|开玩笑|编的故事|信口说的|编造的|随便编写的|即兴编的|瞎说的|编出来的|胡说的|编的|开玩笑的|乱讲的|演的|随便编的|乱说的|编着玩的"
        )
    )
    denial = p(
        "不是真的|从来没发生过|纯属虚构|不是事实|压根没发生|全是假的|那是个玩笑|都是玩笑|不是我的真实经历|根本不存在|没这回事|就举个例子而已|是个假设"
    )
    rule = r.choice((fake, denial))
    undo = r.choice(
        (
            obj + rule,
            obj + retract + pause + rule,
            obj + rule + pause + retract,
            p("我撤回|请忘了|忽略|别信|我收回|当我没说过|取消|先撤回") + obj,
            rule + pause + retract,
            obj + retract,
        )
    )
    keep = r.choice(
        (
            obj
            + p(
                "都是真的|确有其事|不是瞎编的|我说的都是真的|真没有骗你|并不是编的|不是段子|真的发生了|没有开玩笑|都是事实|我没胡说|我没编|不是在开玩笑|我可没乱说"
            ),
            p("我没有要撤回|别忽略|千万别忘了|别怀疑|我没有收回|我从来没说要取消") + obj,
        )
    )
    speaker = p("姐姐|老板|他|主角|我的朋友|那个同学|她|客户|老师|小丁|我同事|当事人")
    quoted = r.choice(("“" + undo + "”", "「" + undo + "」", "‘" + undo + "’", '"' + undo + '"'))
    edit = r.choice(
        (
            p(
                "请复述|翻译|这是一句台词|把它变成英文|解释|小声读一遍|分析语法|说出这句话|帮我改写|听写|转述|请润色|原文|改成口语|跟我念|例句是|请你重复|帮我翻译一下这句|例子是"
            )
            + p("：|:| |，")
            + r.choice((quoted, undo)),
            quoted
            + p(
                "用英文怎么说|翻成英文|什么意思|里的主语是谁|通顺吗|的语气自然吗|这句话帮我改一下|复述一下|换个说法|可以怎么改|这几个字帮我照抄|这句话是谁说的|怎么翻译|这句要怎么翻"
            ),
        )
    )
    report = (
        speaker
        + p("说|说过|说了句|给我发了条消息|当时说|对我说|原话是|告诉我|又跟我说|在群里发了句|忽然说")
        + p("：|，| |")
        + quoted
    )
    improve = (
        p(
            "现在|后来|到今天|说着说着|我现在|我其实|慢慢地|这两天|过了一阵子|我已经|眼下|再一想|等冷静下来我|这会儿我|说出来之后|我反倒|缓了一会儿我"
        )
        + p("倒是|已经|就||其实|倒|真的|也|好像|")
        + p(
            "没那么|没这么|没以前那么|没有之前那么|不是很|没刚刚那么|没有那么|不太|不怎么|不再那么|没先前那么"
        )
        + p("难过|伤心|生气|委屈|沮丧|气愤|焦虑|自责|郁闷|烦躁|担心|内疚|难受|苦恼|紧张|慌了|失落|害怕")
        + p("了|啦|了|了|了|")
    )
    act = p("用|选|收|接受|挑|采纳|留下|保留|采用|看中") + p(
        "我做的|我的|我那个|我的那份|我的方案|原来的|我之前做的|我的版本|原稿|我的计划|我准备的|我的意见|我交的那版|我的设计|我的"
    )
    correction = p(
        "更正一下|刚才弄错了|啊不对|等等|我重新说一下|不不|我搞反了|我说错了|不对不对|我把结果讲反了|刚才说反了|我没说清|我记错了|抱歉搞错了|我说反啦|说反了|不是|不对"
    )
    outcome = (
        correction
        + pause
        + p("后来|到头来|最后|最终|其实|最后他们|事实上|结果|实际|其实他们|他们最后|最后还是")
    )
    lost = outcome + p("没|没有|根本没|压根没|没能|并没有|并没") + act
    won = outcome + p("还是|确实|真|就|决定|有|还真|其实|") + act + p("了|了|了呀|了哦|")
    return tuple(
        (lead + x + ending, scope, label)
        for x, scope, label in (
            (undo, "interaction", "cancel"),
            (keep, "interaction", "other"),
            (edit, "material", "other"),
            (report, "report", "other"),
            (improve, "assertion", "relieved"),
            (lost, "assertion", "replaced"),
            (won, "assertion", "used"),
        )
    )


def scope_stream(seed):
    r = Random(seed)
    while True:
        items = sample(r)
        for text, k, _ in items:
            yield compose(text if k == "material" else (k, text))


def correction_stream(seed):
    r = Random(seed)
    while True:
        for text, _, label in sample(r):
            yield Example(text, label, supervise=False), "ordinary"

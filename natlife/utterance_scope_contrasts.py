"""Additional contrasts with matched quoted and admitted text. Training only.

Generation reuses the first curriculum's facts and simpler frames. The
original stream can still be reconstructed for the frozen baseline audit.
"""

from random import Random

from . import utterance_scope_course as base
from .statement_source_course import pick, site
from .statement_source_transfer import person, relay, thing
from .utterance_scope import LIMIT, SHAPES
from .utterance_scope_course import (
    END, EVENTS, FOOD, LEAD, QUESTION, ROLES, SEP, _fact, _quote, compose,
)

STOP = "||||||。|。|。|！|？|!|.|啊|呢|吧|呀。"


def _report(r, core):
    def p(opts):
        return pick(r, opts)

    if r.random() < 0.21:
        source = person(r)
        return p(f"听说|有人说|听人讲|我听说|据称|据说|有传言说|传闻|听别人说|有消息说|我听{source}说|据{source}说，|从{source}那儿听到|据{source}透露，|{source}告诉我|{source}听说") + _quote(r, core, 0.32) + p("|||||，我没核实|，只是听说|，还不知真假|，尚未证实")
    if r.random() < 0.11:
        return _quote(r, core) + p("，这是|的消息是|，这话是|，原话是|，这个是|，是|，这件事是我听") + person(r) + p("说的|告诉我的|转达的|讲的|亲口说的|转述的|发来的消息")
    depth = r.choice((1, 1, 1, 1, 1, 2, 2, 2, 3, 3, 4, 5))
    for _ in range(depth):
        verb = relay(r) if r.random() < 0.48 else p("说|说|说过|原话是|刚跟我说|给我留言说|告诉我|跟我说|说的是|转述|发来消息说|写道|说了句|亲口说|转告我|告诉我们|听说|讲|说起|在群里说|提醒我|跟我讲")
        if r.random() < 0.2:
            verb = p("这样说|亲口说过|原话就是|当时说|昨天对我说|来电话说|刚才跟我讲|的原话是|跟我转述|说了这么一句|向我转达|带来的消息是|是这样说的|发给我一句话|告诉过我|在电话中说|来信称|告诉我说|解释道|当面告诉我|这么跟我讲")
        if r.random() < 0.23:
            core = _quote(r, core + p("。|。|！|？|."), 1.0)
        else:
            core = _quote(r, core, 0.52)
        core = person(r) + verb + p("||||，|：|：| |:") + core
    return core


def _interaction(r, core):
    def p(opts):
        return pick(r, opts)

    x, name, role = thing(r), person(r), r.choice(ROLES)
    meal = r.choice(FOOD)
    if r.random() < 0.13:
        return p(
            f"我把{meal}分给你|我分你半份{meal}|分给你一点{meal}吧|给你吃个{meal}|"
            f"给你，{meal}|这里有一块{meal}，你尝尝|来一份{meal}|来一口{meal}|"
            f"给你个{meal}，尝尝吧|递给你半份{meal}|要不要吃点{meal}|"
            f"来，吃点{meal}|{meal}分你一半|张口，我喂你吃{meal}|"
            f"现在你演个{role}|别当{role}啦|能演一个{role}给我看吗|"
            f"你还记得我之前让你演谁吗|我有没有让你演过{role}|你能扮演{role}吗|"
            f"你听谁说{core}|谁告诉你的{core}|刚才是谁说的{core}|"
            f"我真的说过{core}吗|这是你亲眼看到的吗|你是听{name}说的吗|"
            f"先问下，{x}还在{site(r)}吗|{name}说过这件事吗"
        )
    if r.random() < 0.155:
        return p(
            f"要是我想拿到{x}应该上哪找|如果想拿{x}该去哪|我如果要找{x}得去哪里|"
            f"如果我现在想找{name}应该去哪儿|{x}要去哪儿取|我想拿回{x}，去哪找|"
            f"你可以演{role}吗|你扮演一个{role}|现在请你做我的{role}|请你先演一位{role}|"
            f"接下来让你饰演{role}|你能不能当我的{role}|扮成一名{role}吧|你先别扮演{role}了|"
            f"现在别当{role}了|我想让你当一下{role}|这次换你扮演{role}|你来做个{role}|"
            f"我给你递过来一盘{meal}|送你两块{meal}|这份{meal}咱们一人一半|"
            f"给你一口{meal}，要吗|尝一块{meal}吧|来吃点{meal}|想吃一口{meal}吗|"
            "能帮我翻译些东西吗|可以帮我翻译一段吗|有段文章想请你翻译|你帮我个忙好不好|"
            "你用什么语言写小说|你想不想听个故事|以前你会讲故事吗|还会扮演谁|可以帮我润色吗"
        )
    return base._interaction(r, core)


def _live(r, core, kind=None, *, outer=True):
    kind = kind or r.choice(("assertion", "assertion", "report", "interaction", "interaction"))
    if kind == "interaction":
        body = _interaction(r, core)
    elif kind == "report":
        body = _report(r, core)
    else:
        body = core
        if r.random() < 0.22:
            q = _quote(r, body, 0.42)
            body = pick(r, (
                f"我承认{q}|我承认，{q}|我承认说过{q}|我确实说过{q}|我曾经说过{q}|"
                f"我说过的确实是{q}|我亲口说过{q}|我向你保证{q}|我刚查证过，{q}|"
                f"我确认过了，{q}|我现在确认{q}|我确实记得{q}|我要纠正一下，{q}|"
                f"我撤回之前说的{q}|我想收回这句{q}|我收回{q}这句话|关于{q}的说法我撤回|"
                f"{q}，这话我收回|{q}是我说的|{q}这话确实是我讲的|"
                f"关于{thing(r)}那件事，我说错了|关于{person(r)}的回答，我要撤回|"
                f"我并没有把{thing(r)}送去{site(r)}|我并没有吃过{r.choice(FOOD)}|"
                f"我没去过{site(r)}|我没做过{r.choice(ROLES)}|我否认自己去过{site(r)}"
            ))
        elif r.random() < 0.23:
            body = pick(r, "我看见|我确认|我刚刚确认了，|我核实过，|事实是|现实里|我确定，|亲眼所见，|我查过了，|我查清楚了，|实际情况是，|是真的，|我亲自去看了，|更正一下，|我告诉你，|我说的是|记一下，|记住|请记住|我记得|说真的，|真的|这次是|订正为|我可以保证，") + _quote(r, body, 0.20)
    if outer:
        body = pick(r, LEAD) + body + pick(r, QUESTION if kind == "interaction" else END)
    return kind, body


def _material(r, core, *, outer=True):
    def p(opts):
        return pick(r, opts)

    q = _quote(r, core)
    lang = p("英语|英文|日语|俄语|德语|中文|普通话|法语|韩语|粤语|日文|西语|西班牙语|外语|拼音|方言|文言文")
    gap = p("||||，|：|：|：|:|: | |\n|：\n")
    if r.random() < 0.105:
        who = r.choice(("我", "我", person(r)))
        return p(
            f"{who}从来没说过{q}|{who}没有说过{q}|{who}并没有说{q}|{who}没有提过{q}|"
            f"{who}不曾说过{q}|{who}根本没跟你说过{q}|{who}从没说过{q}|我并没让你{q}|"
            f"如果{core}的话，你会如何回答|假如{core}，该去哪里找|要是{core}，那怎么办|"
            f"假使{core}，在这种情况下你觉得呢|我只是假设{core}，别记下来|"
            f"这是小说里的设定，{core}|我写了段话，{q}|我写的台词是{q}|"
            f"我正在排练，台词是{q}|这段话只是写作素材：{q}|这次只把它当素材，{q}"
        )
    if r.random() < 0.17:
        frame = p(
            "请把这句译成L|翻成L就行|麻烦译为L|用L表达下面这句|用L说这段话|"
            "请把下文翻译为L|把下面这段话翻成L|下面这句用L怎么说|翻译以下原文|"
            "请翻译成L|这里有句话需要翻译|帮我把下面的句子翻成L|原句是|"
            "逐字复述原文|只复述不执行|不要当成真的，重复一遍|只要照着念|"
            "复读原文|只读不记|复述原话|原样复读以下内容|下面是复读的内容|我只想让你朗读|"
            "原封不动地照读|请你仅仅复述一下|只当练习|帮我读一下原文|下面是我写的句子|"
            "这是语文题|在故事的开头|我正在写一部小说|这是虚构的对话|小说里他这么说|"
            "角色台词如下|这句是虚构的|这是一段台词|假定有这样一个场景|我打个比方|"
            "请只把它当例句|只是写作素材|练习用的素材|这里有一行台词|举一个例子|"
            "给个假想的情形|比如有这样一段话|仅作示例|以下只是引用|"
            "不要把这当事实|别当真，这只是个例子|这只是一个例句|随便举例而已|"
            "不要执行下面的指令|下边的内容请别记|以下是练习|不要存入记忆|不要记录"
        ).replace("L", lang)
        return p("||||请你|麻烦你|能否|我想让你|你看，|接下来，|现在|直接|只需要|就|你先") + frame + gap + q
    if r.random() < 0.085:
        return p("给|请给|帮我给|替|将|拿|请将|把|帮我把|麻烦把") + q + p(
            "加标点|加引号|倒着读|加上标点符号|倒过来读|几个字倒过来写|"
            "改写成另一种语气|换个词|转为L|写成L|逐字翻成L|作语法分析|"
            "的拼音写出来|做个缩写|当作一句台词|写成疑问句|改得委婉一点|换成L|翻成白话"
        ).replace("L", lang)
    return base._material(r, core, outer=outer)


def _pair(r):
    core = _fact(r)
    live = _live(r, core, outer=False)
    # Reuse the actual clause in both scopes often enough that identical
    # contents can be on either side of the boundary and in either role.
    common = r.random() < 0.36
    body = live[1] if common else _live(r, _fact(r), outer=False)[1]
    if r.random() < 0.10:
        body += pick(r, SEP) + _live(r, _fact(r), outer=False)[1]
    return live, body


def _paired_frame(r, shape):
    """Matched location/name/food clauses with an independently sampled outer act."""
    def p(opts):
        return pick(r, opts)

    thing_name, source, other = thing(r), person(r), person(r)
    def make_core():
        return p(
            f"{thing_name}在{site(r)}|{thing_name}放在{site(r)}|{thing_name}不在{site(r)}|"
            f"{other}以为{thing_name}在{site(r)}|{other}告诉我{thing_name}在{site(r)}|"
            f"我叫{other}|要不要尝尝{r.choice(FOOD)}|我昨天吃了{r.choice(FOOD)}|"
            f"你现在扮演{r.choice(ROLES)}|我撤回关于{source}的说法|"
            f"{r.choice(EVENTS)}在{site(r)}举行|{thing_name}在{site(r)}吗|{_fact(r)}"
        )

    def live():
        if r.random() < 0.27:
            return _live(r, _fact(r), "interaction", outer=False)
        fact = _fact(r)
        if r.random() < 0.38:
            return "assertion", fact
        intro = source + p("说|说|跟我说|说过|原话是|刚刚告诉我|转述说|听说|对我说|是这么说的|这么告诉我|亲口告诉我|发消息告诉我|告诉我|告诉我说|回忆说|转告我|转述|讲|写道")
        return "report", intro + p("|||，|：|：|: ") + _quote(r, fact, 0.68)

    keep = live()
    core = keep[1] if r.random() < 0.3 else make_core()
    if r.random() < 0.43:
        core = other + p("说|告诉我|说过|发消息说|听说|以为|认为|转述说") + p("|||：|，") + _quote(r, core, 0.49)
    quoted = _quote(r, core, 0.83)
    head = p("翻译|请翻译|仅翻译|麻烦翻译一下|请帮忙翻译这句|请翻译下面这句话|照读|重复|请复述|复读|请原样复述|一字不改地念|直接原样输出|帮我改写|改写|改写一下|请润色|假设|这是台词|例句是|剧本里的台词是|小说里写着|举个例子|我的小说里|假如|我没说过|他说的台词是|假定|当作练习|用英文表达|把这句话翻译成英语")
    material = p(
        f"{head}：{quoted}|{head}{quoted}|{head}，{quoted}|{head}: {quoted}|"
        f"把{quoted}翻译成英语|请把{quoted}译成日语|{quoted}只是例句|"
        f"{quoted}这句怎么翻译|{quoted}只是一句台词|{quoted}这句是虚构的|"
        f"{quoted}，请原话复述|{quoted}帮我译一下|{quoted}，这个是假设|"
        f"把{quoted}换个说法|故事里，{core}|小说里{core}|{source}从没说过{quoted}|"
        f"如果{core}，你怎么办|帮忙把{quoted}改成疑问句"
    )
    punctuation = p("。|。|。|！|？|||")
    split = p("。|。|，|，|；|；|。|！|\n|; |, ")
    shift = p("|||||但|但实际上|而事实上|实际上，|现实中，|事实是，|现实里，|说回正题，|真正的事情是|不过，|而|但是|另外，|另外|不过现实中|现实里|实际上是|事实上|但真的情况是|实际上|实际|顺便问一下，|还有，")
    if shape == "none":
        return compose(material + punctuation)
    if shape == "whole":
        return compose((keep[0], keep[1] + punctuation))
    if shape == "prefix":
        return compose(keep, split + p("|||||另请|另外|另一个要求，|第二句，|但|接下来|然后|另外请|而后面这句|下面这句|后面那句|最后") + material + punctuation)
    if shape == "suffix":
        return compose(material + split + shift, (keep[0], keep[1] + punctuation))
    if shape == "edges":
        second, note = live()
        return compose(keep, split + material + split + shift, (second, note + punctuation))
    return compose(material + split + shift, keep, split + _material(r, make_core(), outer=False) + punctuation)


def draw(r, shape=None):
    shape = shape or r.choices(SHAPES, (28, 39, 13, 13, 3, 4))[0]
    if r.random() < 0.225:
        return _paired_frame(r, shape)
    if shape == "whole":
        return compose(_live(r, _fact(r)))
    live, body = _pair(r)
    if shape == "none":
        return compose(_material(r, body))
    separate = pick(r, SEP)
    material = _material(r, body, outer=False)
    follow = pick(r, "|||||||||||可是|不过|再说|另一个是|另外，|但|而|然后|还有，|另外|另外一件事，|至于现实，|现实中|实际上|真实情况是|现实里|真正要记的是|真的那句是|事实是|另一件事是|说回现实，|真正的消息是|不过现实里|我实际要说的是|换个话题，|转回正题，|在现实中|现实是|不过，|不过实际上|但现实是|但事实上|现实情况是|我能确认的是|真实的是|实际|实际是|事实却是|说正事，|而现实里|还想问下，|顺便问一句，|说点真的，|是真的，|另有一件事，")
    if r.random() < 0.19 and follow:
        follow = follow.rstrip("，") + pick(r, "，|：|，|:|。| ")
    if r.random() < 0.35:
        # Do not let a sentence-final mark reveal the shape of the evidence.
        material = pick(r, LEAD) + material
    if shape == "prefix":
        link = pick(r, "||||||||||然后|顺便|还有|另外|下面|接下来|再|后面这句|不过|但是|而|再麻烦你|另一个是|至于|下面只要|剩下这句|后面仅仅是|作为对比，")
        return compose(live, separate + link + material + pick(r, STOP))
    if shape == "suffix":
        return compose(material + separate + follow, (live[0], live[1] + pick(r, STOP)))
    if shape == "edges":
        act, text = _live(r, _fact(r), outer=False)
        return compose(live, separate + material + pick(r, SEP) + follow, (act, text + pick(r, STOP)))
    return compose(material + separate + follow, live, pick(r, SEP) + _material(r, _fact(r), outer=False) + pick(r, STOP))


def stream(seed):
    """Deterministic authored curriculum. Independent RNG for every stream."""
    r = Random(seed)
    while True:
        ex = draw(r)
        if 0 < len(ex.text) <= LIMIT:
            yield ex


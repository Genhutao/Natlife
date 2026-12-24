"""Learn appraisal polarity relative to its holder and object. Offline examples only."""

from .relationship import SKIP, TRACE
from .relationship_activity_fit import NAME as PARENT
from .relationship_activity_fit import examples
from .relationship_fit import run, signature
from .relationship_scope_fit import contexts
from .relationship_witness_fit import bind

NAME = "n1_relationship_appraisal"
DEV = frozenset(
    signature(t)
    for t in (
        "现在我觉得我挺好啊",
        "我对自己越来越满意了",
        "你也会觉得自己不够好么",
        "你也会对自己失望吗",
        "我以前很讨厌自己",
        "我最开始并不喜欢自己",
        "我开始认可我自己了",
        "我觉得自己写的字挺好的",
        "我昨晚对自己特别失望",
        "你会对自己的回答不满意么",
        "我越来越不认可自己了",
        "我对自己不满意",
        "你对你自己满意吗",
        "我现在觉得我也没那么差",
        "我越来越觉得自己还不错嘛",
        "我觉得自己的作品很糟糕",
        "我对自己还算满意",
        "我对自己的表现不太满意",
        "你觉得我不够好么",
        "我没说我不够好",
        "假如我觉得自己不行呢",
        "我觉得你很棒",
        "她说我对自己太苛刻",
    )
)


def pairs(r):
    pick = lambda s: r.choice(s.split("|"))
    start = pick(
        "|||||||||嗯，|我跟你说，|说实话|其实|不过|想了一下，|但|而且|说起来|坦白说，|细想一下|哎，|唉|确实|现在|后来|最近|一开始|以前|刚开始|可是现在|但是现在|如今|那时候|这阵子|老实讲，|这几天|今天|有段时间|昨天"
    )
    when = pick(
        "||||||真的|终于|现在|如今|好像|其实|倒是|有时|小时候|最近|也|以前|开始|从前|偶尔|当时|突然|一直|一度|已经|总算|又|反而|以前真的|有点|有点儿|这两天"
    )
    end = pick("|||||||呀|啊|嘛|呢|了|了|了呀|了啊|。|啦|了吧|啊。|…|哎|哦|的|的呀|的。|！|喵")
    q = pick("吗|吗|吗|吗？|么|嘛|吗呀|不|么？|对吧|过吗|过么|吗喵|吧|的时候吗|嘛？|吗啊|呢|么喵")
    reflex = pick(
        "自己|自己|自己|自己|现在的自己|我自己|我自己|我自己|自己这个人|现在的我|这样的自己|我|我这个人|这样的我|我本人|我自个儿"
    )
    own = pick(
        "自己|你自己|自己|自己|现在的你|你自己|你自个儿|你自己|你本人|自己本身|现在的自己|这样的自己|这样的你"
    )
    think = pick("觉得|觉得|认为|感觉|觉得|以为|觉着|发现|感觉到|看着|觉得吧，|发现其实|相信|觉得其实")
    ask = pick(
        "|||||话说|那|那么|那你呢，|我问你，|你说|对了，|小猫，|我想知道|请问|所以|我想问一下，|我只是好奇，|我想听听，"
    ) + pick(
        "你|你|你|你自己|你现在|你也|你平时|你有时|你也会|你是不是也会|你有没有|你会不会|你会|你会|你有时候也会|你也曾|你觉得你|你是否会"
    )
    work = pick(
        "作品|饭|画|打扮|字|手艺|安排|练习|回答|想法|状态|考试成绩|稿子|表现|计划|这份工作|新发型|能力|照片|文章|成绩|新衣服|这次表现|新设计|造型|第一份作品|作品质量|上一次的表现"
    )
    mod = pick(
        "|||||真的|特别|有些|相当|很|越来越|也挺|好|挺|非常|有点|还蛮|有一点|其实很|还是|一直|十分|还算|好像|真的挺"
    )
    for tone, esteem, adj, verb in [
        (
            "warm",
            "满意|满意|满意|有信心|有了信心|有好感|感到满意|感到自豪|自豪|有点信心|充满信心|有信心了|挺满意|比较满意|还算满意|很满意",
            "挺好|很好|挺好|很好|很棒|很优秀|挺棒的|特别好|很不错|挺不错|不错|还不错|也不错|挺好的|值得被爱|值得肯定|不赖|还可以|很可爱|好棒|还挺好|很有价值|做得很好|没那么差|挺了不起|值得喜欢|也很好|挺好看的|并不差|很出色|其实很好|挺优秀|很了不起|不差|足够好|已经很好了|很了不起",
            "欣赏|欣赏|认可|肯定|认同|喜欢|接纳|接受|赞赏|爱|相信|看得起|疼爱|珍惜|善待|爱护|照顾|支持|尊重|爱惜|中意",
        ),
        (
            "cold",
            "失望|失望|失望|不满意|不满意|不满|很不满意|感到失望|没信心|不太满意|感到不满|丧失信心|不再满意|不够满意|不抱希望|失去信心|没什么信心|失去了信心|很失望|失望透了",
            "不够好|不够好|不够优秀|很糟糕|不行|不好|太糟了|很没用|很差|太没用了|不太好|很失败|特别差劲|太差了|挺差的|不值得被爱|一无是处|太笨了|好没用|很糟|没什么用|没有价值|不值得被喜欢|有些差劲|不讨人喜欢|很讨厌|很没价值|做得不够好|一点也不好|糟透了|差劲|不优秀|不够出色|不值得喜欢|不怎么样|很不好",
            "讨厌|厌恶|厌烦|不认可|不肯定|否定|不认同|很难接受|不喜欢|不相信|不爱|看不起|不再喜欢|瞧不起|嫌弃|不欣赏|不接纳|很难接纳|不满意|恨|怀疑|不再爱|不太喜欢|不再欣赏",
        ),
    ]:
        state = ("state", "user", "reflexive", tone)
        question = ("ask", "agent", "reflexive", tone)
        a, b, v = pick(esteem), pick(adj), pick(verb)
        for phrase, question_form in [
            ("对" + reflex + mod + a, "对" + own + mod + a),
            (think + reflex + b, think + own + b),
            (mod + v + reflex, mod + v + own),
            (mod + think + reflex + b, mod + think + own + b),
        ]:
            yield start + "我" + when + phrase + end, state
            yield ask + question_form + q, question
        # Contrast self-judgement with a judgement about one's work,
        # quoted/hypothetical judgements and the other speaker.
        pos = (
            pick("自己|我自己|自己|我")
            + pick("的|的|做的|写的|刚刚做的|这次的|昨天的|以前的|之前的|刚才的")
            + work
        )
        yield start + "我" + when + "对" + pos + mod + a + end, SKIP
        yield start + "我" + when + think + pos + b + end, SKIP
        yield ask + "对" + own + "的" + work + mod + a + q, SKIP
        yield (
            pick("如果|假如|要是|假设|假如说|倘若|假使|万一|假设一下，")
            + "我"
            + when
            + think
            + reflex
            + b
            + pick("呢|怎么办|呢？|的话|的话呢|，你会怎么做"),
            SKIP,
        )
        yield (
            pick(
                "这是台词：|请翻译“|请复述这段话：|复读：|有句歌词是“|重复一下，|读一下这句话：|把这句话改写一下："
            )
            + "我"
            + when
            + think
            + reflex
            + b
            + pick("|”|”。|！"),
            SKIP,
        )
        yield (
            start
            + "我"
            + when
            + think
            + pick("你|他|她|对方|朋友|他自己|你自己|别人|我朋友|你们")
            + b
            + end,
            SKIP,
        )
        yield ask + think + pick("我|他们|朋友|别人|她|他|你朋友|我这个人|我的朋友") + b + q, SKIP


def course(r):
    for fn in (examples, pairs):
        for t, v in fn(r):
            if signature(t) not in DEV:
                yield t, v


if __name__ == "__main__":
    run(
        seed=4926081,
        steps=4550,
        name=NAME,
        parent=PARENT,
        resume=True,
        draw=course,
        count=3450,
        rate=0.00031,
        schema=TRACE,
        examples=contexts,
        binding=bind,
        sources=(
            "relationship_scope_fit.py",
            "relationship_witness_fit.py",
            "relationship_affect_fit.py",
            "relationship_activity_fit.py",
            "relationship_appraisal_fit.py",
        ),
    )

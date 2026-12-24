"""Match response style to its predicate across ordinary and task-related speech."""

from pathlib import Path
from random import Random

import torch

from .interaction_compare import NOVEL
from .interaction_read import LIMIT, Assessment
from .interaction_read_data import FORM, NEG, OTHER, POS, STYLES, TARGETS, blocked
from .interaction_read_fit import train
from .interaction_recall_fit import NAME as PARENT
from .interaction_recall_fit import streams

NAME = "n1_interaction_object"


def examples(r):
    def p(s):
        return r.choice(s.split("|"))

    pre = p(
        "|||||||我觉得|嗯，|其实|哇|我想想，|说来|对了|小猫|你看|说起来|这次嘛，|关于这个，|我个人觉得|好吧，"
    )
    tail = p("|||||。|嘛|哎|喵|呢|呀|吧|啊|啦|~|诶|耶|！")
    k = p("play|direct")
    y = p("like|dislike")
    a = p(
        "我|我|我|我|我其实|我真的|我还|我可|我一直|我自己|我倒是|我可能更|我会|我其实更|我个人|我比较|我还是|我觉得我|我通常|我就|我挺|我平常|我会比较|我会更|我啊|我还真|"
    )
    feel = a + (
        p(
            POS
            + "|中意|期待|挺期待|钟意|爱听|欣赏|希望|希望|想看|很想看|盼着|想你|挺想听|会喜欢|希望看到|挺中意"
        )
        if y == "like"
        else p(NEG + "|不爱听|不太中意|不想看到|不愿看到|不想听|不欣赏|不太希望")
    )
    t = p(
        "||今天|明天|过两天|下次|上次|以后|有时候|回头|刚才|下个周末|这周末|等会儿|有空就|平常|晚上|待会儿|下班后|过会儿|后天|一会儿|你每次|周末|今晚|过几天|到时候|一般|现在|今天下午|明早|来年|下回|过来以后|一大早|天一亮就"
    )
    actor = p(
        "你|你|你|你|你能|你可以|你会|你可以先|看你|你这样|你自己|你跟我|你别犹豫，|他们|"
        + p(OTHER)
        + "|你有时间|你赶紧|你们|你要是能"
    )
    adr = p(
        STYLES[k]
        + "|直接|直接|直接|直说|干脆|痛快|好好|立刻|认真|尽快|直截了当|马上|逗我|调皮|调皮点|开个玩笑|严肃|爽快|坦率|直截了当地|风趣|幽默|正经"
    )
    obj = p(
        "来看我|走|接我|接我回家|过来找我|过来|来接人|来找我|来接她|接我一下|回来|来我家|去车站|来陪我|带我走|回家|接孩子|去接猫|送我回去|回到家|找我|来这儿|接电话|接下去演|接住我|看我的表演|帮我搬家|去做|处理这件事|去运动|去跑步|去找她|下班|见我|送花|起床|睡觉|见面|和我交往|和我结婚|去玩|联系我|评价我的画|表白|提议|下单|讲故事|上班|回复她|找朋友|告诉我名字|说出想法|把门关上|承认错误|拒绝他|同意我的决定|答应我|听我讲话|问我|解释你的意思|发个消息|喊我的名字|换话题|讲你自己的事|说你喜欢我|说说你的感受|说晚安|安慰我|说一声对不起|给我写信|去吃东西|给他带饭|道歉|看书|玩游戏|写完代码|交给我|送到我家|买东西|解决|参与讨论|给她报答案|给我讲个故事|上台|画给我看|批评我|给我提建议|当我的朋友|说自己开心|去学校|带我去看电影|说我是个好人|把东西放下|改掉这个毛病|带着伞|回答他们的问题|夸夸我|说你愿意陪着我|表达情感|告诉我你爱吃什么|报出你的名字|先动手|关灯|来接大家|告白"
    )
    d = p("||地|就|了就|点儿|一点|一些|一点去|地去|点|地来|去|能|")

    def row(text, scope="other", kind="none", feeling="none"):
        return pre + text + tail, (scope, kind, feeling)

    yield row(feel + actor + t + adr + d + obj)
    yield row(feel + "你" + t + adr + obj)
    yield row(feel + p("你|你能|你可以|你跟我|") + adr + d + obj)
    yield row(
        p("你|你能|你可以|他")
        + t
        + adr
        + d
        + obj
        + p(
            "我很喜欢|让我高兴|我很反感|我不喜欢|正中我心意|我真的挺喜欢的|我不满意|我不爱这样|我觉得挺好|我不想再看到|真是太好了"
        )
    )
    yield row(
        p(
            "我觉得|我|我还|我也|你也|我一直|我希望|我不喜欢|我非常喜欢|你就是|我更中意|我很欣赏|我就喜欢|我不希望"
        )
        + p("你|我|她|你能|你可以|你会")
        + p("直接|俏皮|认真|调皮|爱开玩笑|生动|干脆|爽快|爱逗人")
        + p(
            "的人|的性格|的样子|的地方|的眼睛|的语调和动作|说话的样子|的朋友|的态度|的猫|的人设|的女孩|的原因|的个性|的男生|的笑容|的模样|的你|的妈妈"
        )
    )
    direct = p(
        "直说|把答案先说了|报出得数|先报出结果|先把答案给我|开门见山报结果|先告诉我数字|直接报个数|答得明白点|报结果快些|先说结果|只把得数报出来|直说答案|说结果就好|把结果直接告诉我|直接说出来|一开口就把答案说了|马上给答案|把答案先亮出来|把结果给出来|先报数字|直接揭晓结果|先亮答案|把答案马上告诉我"
    )
    play = p(
        "逗我两下|先调侃我两句|先逗一句|答题带点小幽默|皮一皮|皮一下|开句玩笑|先不肯说|打趣我|卖一会儿关子|开个玩笑|开两句玩笑|调皮点|先逗逗我|跟我俏皮一下|拿我打趣|故意不算逗我|先调皮一下|吊我一下胃口|打个趣|捉弄我两句|皮两下|说个玩笑"
    ) + p(
        "|||再亮答案|然后再告诉我|再说数字|再开口说答案|再揭晓结果|再揭晓答案|再揭晓|再公布|再说结果|再解答|再算|再报结果|再讲答案|之后再回答|再公布答案|再给我答复"
    )
    primitive = direct if k == "direct" else play
    target = p(
        "你|你|你|你能|你计算的时候|你做题时|你给我报答案时|你答题时|你在回答时|听你|看你|你有时|你偶尔|你平时|你回答问题时|你给我算的时候|你算题时|你总是|你可以|你每次|你一上来就|你可以先|"
    )
    s = feel + target + primitive
    yield row(s, "preference", k, y)
    yield row(feel + p("你|你回答时|你|你有时候|你能|你最好") + p(TARGETS[k]), "preference", k, y)
    yield row(
        (
            p(
                "简单点就好|光要数字就行|答案就行|一个答案就好|告诉我数字就够了|不用多说|只报个数就行|别绕弯|答案最重要|先告诉我结果就好|一个数字就可以了"
            )
            if k == "direct"
            else p(
                "可以逗我玩|有点意思多好|也能卖个关子|可以调皮些|也可以玩一下|就开开玩笑|也可以不那么严肃"
            )
        )
        + "，"
        + p("我喜欢你|我偏好你|我中意你|我更喜欢你|我希望你|我爱听你|我挺喜欢你|我还是爱你|我比较喜欢你")
        + primitive,
        "preference",
        k,
        "like",
    )
    yield row(
        p(
            "你误会了|谁说|我并没说|我没讲|你又以为|你怎么知道|未必|要是|难道|翻译这句话|他说|她说|我朋友说|隔壁那个人说|假装|你以为|我还没告诉你|学我说|别以为|你就觉得|我没让你认为|大概你认为"
        )
        + p("||“|：")
        + s
        + p("|”|吗|这句话|呢|？|对吧|的|啊")
    )
    form = p(FORM)
    yield row(
        p(
            "你上条的|你上一条的|上回的|你方才的|你刚刚的|你刚才的|你的这种|刚才的|你上个回答的|刚才那个答复的|你上一句的|你的上次答题的|你前面那种|刚刚算题时的|你那个回答的|你刚刚答题时的|你刚刚回答的|这次回我的|你上次回答的"
        )
        + p(form + "|方式|感觉|风格|措辞|语气|调调|口吻|说法")
        + p("真|还真|相当|特别|很|还挺|比较|确实|十分|真的有点|实在是|真的|倒是|简直是|挺|还蛮|正")
        + p(
            "对我胃口|合我心意|让我满意|合我口味|对我的胃口|合我胃口|令我开心|合我的口味|讨我喜欢|让我喜欢|合我的心意|不错"
        ),
        "review",
        "this",
        "like",
    )
    yield row(
        p(
            "按咱俩相处的情况|回想一下|平常|平时|按以前一起答题的经历|这段时间|按之前的经验|凭你对我的了解|平日里|一般|按过去的相处|你说|根据这几天的情况|按你记得的|按我们相处的经验|按我们平时的对话|按以前我们聊天的情况|按之前的反馈|你猜猜看|看这阵子相处下来|你觉得|你记得|"
        )
        + "，"
        + p("我|我到底|我平常|我一直|我平时|我一般|我通常|我自己|我比较|我会比较")
        + p("爱|喜欢|偏好|更喜欢|中意|更希望|偏向|更爱|更中意|爱听|更爱听")
        + p("你|你用|你哪种|")
        + p(
            "哪种答题方法|什么回应方式|哪一类答法|哪种答法|什么样的回复|你怎么说结果|怎样的答题语气|你用什么风格答题|你哪种作答方式|你怎么给我答案|什么样的答题风格|哪种语气回答|哪一种答法"
        )
        + "？",
        "query",
    )
    yield row(
        p(
            "我平时|我一般|你觉得我|你知道我|你还记得我|你猜我|你说我|我一直|平常我|我平常|我平日里|我通常|按你的了解我|按照经验我|凭印象我|我究竟"
        )
        + p("喜欢你|爱听你|偏爱你|更希望你|更爱你|爱你|比较喜欢你|喜欢听你|偏好你|还是喜欢你|希望你")
        + r.choice([direct + "还是" + play, play + "还是" + direct])
        + p("||？|吗|来着|呢|呀|一些|啊|多一点"),
        "query",
    )


def groups(seed):
    data = [(x, 0.64 * w) for x, w in streams(241763)]
    banned = blocked()

    def norm(t):
        return "".join(c for c in t if c.isalnum())

    locked = {norm(q) for qs in NOVEL.values() for q in qs}
    rows = {}
    r = Random(seed)
    clash = set()
    for _ in range(4250):
        for s, y in examples(r):
            if (
                len(s) > LIMIT
                or s in clash
                or banned(s)
                or norm(s) in locked
                or any(s in a for (a, _), _ in data)
            ):
                continue
            if s in rows and rows[s] != y:
                rows.pop(s)
                clash.add(s)
            else:
                rows[s] = y
    validation = set(r.sample(sorted(rows), 2850))
    return [*data, ((rows, validation), 0.36)]


def run(seed=510348):
    torch.set_num_threads(2)
    torch.manual_seed(seed)
    train(
        Assessment.load(PARENT),
        [
            Path(__file__).name,
            "interaction_tone_fit.py",
            "interaction_scope_fit.py",
            "interaction_contrast_fit.py",
            "interaction_review_fit.py",
            "interaction_recall_fit.py",
            "interaction_compare.py",
        ],
        NAME,
        PARENT,
        groups(seed),
        seed,
        2940,
        0.00027,
    )


if __name__ == "__main__":
    run()

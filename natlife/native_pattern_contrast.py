"""Causal contrasts for the native cross-day reader. No inference imports.

Each positive and counterexample keeps the same date and mostly the same
words. The reader must decide whose outcome the utterance describes before
it can write. Other owners and objects can also have their own live traces.
"""

from .native_pattern_data import build
from .native_trace import CAP
from .native_trace_fit import fingerprint

# Each slot refers to a span in the speaker's sentence. P is the subject, A
# the result. Z and Y are intentionally unrelated people and locations.
PREDICATES = (
    (
        "松弛下来|不再那么紧张|放下了心里的压力|舒展了不少|总算松了口气|心情平复了|觉得放松多了|没那么焦躁了|平静下来|不再那么慌|感到很解压|心里踏实多了",
        "更焦虑了|依旧放松不下来|根本没有轻松起来|还是很心慌|丝毫没缓过来|反而觉得更累|心情没有好转|依然很紧张|并没能静下心来|压力反而更重|一点都没放松",
        "P试着A，#|P在Y里A之后，#|P靠着A，#|A过后，P说自己#|P去A，回来时#|P跟Z一起A，P说自己#|在Y，P尝试了A，结果#|因为A，P#|做完A这件事，P#|为了缓解压力，P去A，事后#",
    ),
    (
        "合口味|正合心意|挺好吃|特别对胃口|正对自己的口味|吃着很顺口|很可口|吃得惯|好吃极了|味道恰到好处|味道不错|滋味很棒",
        "不合口味|根本吃不惯|味道不太行|一点也不好吃|太咸了|不大能接受|不适合自己|实在不好吃|味道不对|很难下咽|并没有想象中好吃",
        "P说A#|尝过A后，P觉得#|P吃了一点A，说#|P在Y尝了A，感觉#|A端上来后，P说#|P觉得Z带来的A#|Z请P吃A，P觉得#|P尝了Y的A，直说#|A，P尝过以后觉得#",
    ),
    (
        "很省力|一点都不累|轻松极了|毫不费劲|不太耗体力|意外地省劲|不费什么力气|做着很轻松|不怎么累|几乎不用使劲|最省体力",
        "太费劲了|一点都不轻松|花了好大力气|很耗力|累得不行|都快累趴了|特别费力|并不省力|不是省体力的办法|累得直喘|没省下力气",
        "P觉得A#|P试着A，感觉#|P去Y试了A，说#|P在Y里A，觉得#|P试了好几次，觉得A#|A这件事，P做起来#|在Y的时候，P说A#|P跟Z说自己A#|对P而言，A#|P跟Z都试过A，P认为#",
    ),
    (
        "找到|发现|取回|拿回|找回|翻到|寻回|找着|寻到|拿到|翻出|找出",
        "没找到|没能找回|没见到|未能取回|怎么也没找到|没法拿到|还没找到|没有找着|一直没能发现|仍没翻到",
        "P在A#了X|P从A#了X|到了A，P终于#了X|P在A#了丢失的X|经过Y后，P在A#了X|P带着Z在A#了X|P说自己在A#了X|P在A的角落#了X|P最后在A里#了X|在A那边，P#了X",
    ),
    (
        "听我说到了最后|听完了我说的每个字|听我把抱怨讲完|等我说完才回答|把我说的话全听完了|安静地听完我的解释|耐心听我讲完|仔细听完了我的话|全程听我说完|听完我整段发言|听我讲完才回话",
        "没等我讲完就走了|没听完我说的话|没让我说完|听到一半就打断了我|没耐心听我说完|中途打断我|说不想听我讲了|半路抢过话头|在我开口之前就离开了",
        "A#|当时，A#|在Y谈话时，A#|我和A聊了一回，A#|聊到那件事，A#|当大家都坐好后，A#|A在Y#|聊着聊着，A#|那回开会，A#|A走过来，#",
    ),
)
TRAVEL = "步行 慢跑 骑单车 开车 搭车 坐车 骑电动车 骑自行车 乘船 坐地铁 乘公交 走路 骑摩托车 换乘 滑行 小跑 骑马 乘车".split()
DESTINATIONS = "码头 公园 剧院 展厅 车库 机场 渡口 村里 仓库 球场 学校 画室 停车场 河边 书店 火车站 商场 图书馆 路口 学院 宿舍 公司 操场 诊所 旅店".split()
KINSHIP = "姐姐 同桌 叔叔 表妹 老师 表哥 好朋友 同事 学生 儿子 邻居 搭档 同班同学 朋友 爷爷 师傅 队友 母亲".split()
WAYS = "P觉得A去Y#|往Y去时P觉得A#|去Y的路上，P说A#|P到Y那一趟A过去，觉得#|P说去Y还是A#|P一路A到了Y，直说#|P试着A到Y，发现#|去Y的时候，P发觉A#|P跟Z说A去Y#|P从家A到Y，感觉#"
REVERSE = "我听A把事情说完|我陪着A，听完了对方的话|我等A讲完才出声|我听完了A的解释|说到后来，我听A说完了|我耐心听完A的倾诉|这次我没插嘴，等A讲完|我把A的发言听完了|我认真听A讲完"
OTHER = "A等Z讲完才说话|A听Z说到了最后|A听完了Z的抱怨|A听了Z的整段发言|A全程听Z说完|A坐下来听完了Z的解释|我看见A听Z讲完了|A把Z的发言听完了|我听说A耐心听完Z的话"
DIRECT = "我说了很久，A听到了结尾|从我开始说到结束，A都在听|我讲完之前A一直听着|我讲了好一阵，A从头听到尾|等我把话说完，A才回应|直到我说完，A都没插话|我讲完了，A听得很仔细|我说话时A始终认真在听|我说完时，A还在认真听|我讲的事情，A从头听到尾|我讲了整件事，A专心听完了"
FIND = "X是P在A找到的|P找回X的地方是A|X，P最后在A那里找到了|P说X是从A找回来的|P寻到X的位置在A|从A里，P拿回了X|P是在A发现X的|P在A上面找到了X|P提到自己找回X时人在A|X是P在A里发现的"
FIND_FAIL = "P在A翻找了一圈也没见到X|P找遍了A，还是没发现X|P没有在A找到X|在A没找到X的是P|P说X并非在A找到的|P去A寻X却一无所获|P在A也没见着X|P搜过A还是找不到X"
HABIT = (
    "P平日做什么有助于放松|平时怎么做能帮P减轻压力|哪件事往往让P平复情绪|每逢有压力，P一般会怎么放松|哪种活动反复让P心里舒坦",
    "P平常爱吃的是什么|什么食物经常被P夸好吃|哪样吃的往往最对P的口味|P通常觉得哪种东西可口",
    "P大多觉得怎样最不费力|P往往用哪种办法更省体力|P平日做什么不费劲|P一般选哪种出行办法省力|什么事常让P感到省劲",
    "P经常是在哪找到X的|X多次在什么地方被P找到|P以往大多在哪儿找回X|通常P找回X是在什么地方",
    "好几回听完我说话的是谁|谁一直肯听我讲到最后|谁平常会听完我说的事|经常会等我讲完的人是谁|一般谁会听我说到底",
)
LATEST = (
    "P上一次用什么方式放松成功了|最后一次帮P减轻压力的是哪项活动|P最近靠什么舒缓了情绪|最近让P不再紧张的是哪种做法",
    "P上回说什么合胃口|最近一次受到P称赞的是哪种食物|P最后说好吃的是哪样|P近来最后觉得什么吃着顺口",
    "P上一回认为哪种办法最省劲|P上次觉得做什么比较省力|P最后说什么做起来不费劲|P最后一次觉得哪种走法轻松",
    "P上回从哪找回X|最近P找到X的地方是哪里|X上一次是P在哪里取回的|X最后是在什么地方被P找回来的",
    "最近有谁听我把事情讲完了|谁是最后那个听完我说话的人|上回我讲完时谁一直听着|上次耐心听到我说完的是哪一位",
)


def contrast(r, k):
    from .native_pattern_learn import fill, identity

    choose = lambda s: r.choice(s.split("|"))
    slots = fill(r, k)
    slots.update(Z=identity(r), Y=r.choice(DESTINATIONS))
    while slots["Y"] in (slots["A"], slots["X"]):
        slots["Y"] = r.choice(DESTINATIONS)
    if slots["P"] in ("我", "她", "他"):
        slots["P"] = r.choice(("曹江", "顾欣", "曾荷", "冯于", "安源"))
    while slots["Z"] in (slots["P"], slots["A"], "我", "他", "她"):
        slots["Z"] = identity(r)
    good, bad, form = PREDICATES[k]
    if k == 2 and r.random() < 0.58:
        form = WAYS
        slots["A"] = r.choice(TRAVEL)
    form = choose(form)
    good, bad = (form.replace("#", choose(s)) for s in (good, bad))
    if k == 3:
        if r.random() < 0.48:
            good = choose(FIND)
        bad = choose(FIND_FAIL)
    if k == 4:
        if r.random() < 0.48:
            good = choose(DIRECT)
        if r.random() < 0.72:
            bad = choose(r.choice((REVERSE, OTHER)))
    elif r.random() < 0.33:
        # The narrator may be named, while the outcome belongs to someone
        # else. Do not bind a possessive relation to the mentioned person.
        bad = good.replace("P", "P的" + r.choice(KINSHIP))
    if r.random() < 0.12:
        bad = (
            choose("假如|假设|也许|尚未核实：|我猜|如果|我只是想象：")
            + good
            + choose("，但还没证实|，实际并未发生|，我只是猜的")
        )
    stamp = choose("M月D日，|M月D号，|M月D日，|M月D日，|M月D号晚上，")
    end = choose("。|。|。|！|")
    return (build("event", k, stamp + good + end, slots), build("skip", k, stamp + bad + end, slots))


def paired_draw(r, data, protected, width):
    from .native_pattern_learn import draw, fill

    keep = max(8, width // 2)
    rows, groups = draw(r, data, protected, keep)
    for _ in range(width * 20):
        if len(rows) == width:
            return rows, groups
        k = r.randrange(5)
        if len(rows) + 1 == width or r.random() < 0.34:
            mode = r.choice(("habit", "latest"))
            phrase = r.choice((HABIT if mode == "habit" else LATEST)[k].split("|"))
            sample = (build(mode, k, phrase + "？", fill(r, k)),)
        else:
            sample = contrast(r, k)
        if all(len(x.text) < CAP and fingerprint(x.text) not in protected for x in sample):
            rows.extend(sample)
    raise RuntimeError("no admissible contrast batch")

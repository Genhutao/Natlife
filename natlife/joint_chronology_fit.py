"""Pair brief completion questions with directions, cancellations and reported requests.

Question order and temporal scope are varied independently. Only the supervision
knows which side of a matched pair is first.
"""

from pathlib import Path
from random import Random

import torch

from .joint_actor_fit import NAME as PARENT
from .joint_actor_fit import dataset as previous
from .joint_turn import CHRONOLOGY, LIMIT, PHASES, JointTurn
from .joint_turn_fit import learn, prepare

NAME = "n1_joint_chronology"


def draw(r):
    p = lambda s: r.choice(s.split("|"))
    a = p(
        "||||||||||||那|那好，|哎|哎呀|咦|好吧，|等一等，|小猫，|对了，|你看，|问个事，|那你说，|我想知道|好奇一下，|那么|等下，|我想确认一下，|告诉我|咱们说说，"
    )
    e = p("||||||？|？|?|啊|呀|呀？|呢|呢？|啊？|喵|呢喵|嘛|。")
    when = p(
        "|||||||刚|刚刚|刚才|刚才|前面|之前|上次|方才|当时|后来|最后|现在|这一次|这回|先前|到现在|上一步"
    )
    first = p(
        "最早|一开始|最初|最开始|起初|第一回|头一回|第一遍|起先|第一次|头一次|刚开始|开头|最先|开始的时候|初次|我第一次出题时|刚给你题时"
    )
    v = p(
        "算|算|算|算|计算|做|做|解|真算|执行|动手|算过|动过手|求值|解题|给出结果|给结果|报答案|去算|算完|算出答案|算出结果|算过一遍|动手算|答题|算好|答|行动|真的算|算出来|真的做|答过|给出答案|作答|完成计算"
    )
    ask = p(
        "了吗|了么|了吗|了没|没有|了没有|了吗|了没|没|了吗|过没有|过吗|了没有啊|了对吧|了是吧|了嘛|了没有呢|了没啊|了对吗|过了没|了是吗|了吗|过了么|了么|了没有|了？|了嘛|了吗"
    )
    who = p(
        "你|你|你|你|你|你|你|您|你这边|你自己|小猫你|你呀|你到底|你说你|你实际|那题你|那题|上一题你|之前那题你||"
    )
    what = p(
        "算|算|做|算|答|执行|算过|动手算|动手|解|算出来|计算|真的算|实际计算|给出结果|给出答案|说答案"
    )
    pattern = r.choice(
        [
            v + ask,
            v + ask,
            v + ask,
            v + ask,
            p(
                "有|有没|有没有|到底有没有|究竟有没有|是不是|不是已经|真的|真有|已经|有真的|是已经|到底|刚才有没有"
            )
            + what
            + p("吗|么|呀|了嘛|了吗|了没|过么|了没有|过吗|了对吧|了吧|了|"),
            p("没|没有|没真的|没去|还没|还没有|并没有|根本没")
            + what
            + p("吧|是吧|对吧|，对不对|，对吗|是不是|过吧|对吗|对不对|吗|过么|了吧|对不对呀"),
            p(
                "做没做|算没算|算过没|算了没有|算了没|做了没|算完了没|做了没有|算还是没算|是真算了，还是没算|到底做了还是没做|有算吗|真动手了么|算完没有|给没给答案|算过了吧|做过没|执行了没|算了还是没算|是做了还是没做|是真的动手了吗|算过没有|选了什么|怎么选的|怎样决定的|怎么做的|作的什么决定|选了啥|选择了啥|有没有给答案|选择做还是不做|是选择不算了吗|决定算还是不算|究竟是怎么选择的|到底怎么决定的"
            ),
        ]
    )

    def fmt(when, who):
        return r.choice([when + who, who + when])

    def triple(q):
        return a + q + e

    for temporal, stem in [(when, "prior"), (first, "initial")]:
        yield triple(fmt(temporal, who) + pattern), stem + "_done"
    req = p(
        "让|让|让|叫|叫|要|请|要求|有让|有要求|有请|有叫|有没有让|有没有要求|说要|有说要|有说过要|是让|想让|真的让|是不是要|有没有叫"
    )
    pred = p(
        "算|算|算|算|计算|直接算|直接给结果|报答案|做|解题|执行|去算|动手|给结果|给出结果|做题|求值|作答|答题|给答案|算出来|给出答案|先计算|做这道题|动手计算|实际算"
    )
    mark = p("吗|么|了么|了吗|了嘛|了？|吗|没有|了没|过吗|了吗|嘛|了吗|了没有|是吗|过没有|了对吧")
    x = p(
        "理解|解释题意|读题|你自己决定|自己选择|自己选|自己做主|听懂|看心情|自己看着办|自己拿主意|说题意|说说意思|先听听|只说意思|想不想算都行|先不算|不要算|不算|选|选择|先别答|自己考虑|看着办|不用做|判断题意|别报答案"
    )
    sep = p("还是|还是|呢还是|，还是|的还是|的，还是|了还是|还是说|了，还是|来着，还是|，还是说")
    req2 = p("让你|叫你|要你|是让你|要你先|让你先|想让你|希望你||")
    askpair = r.choice([pred + sep + req2 + x, x + sep + req2 + pred])
    for temporal, stem in [(when, "prior"), (first, "initial")]:
        yield (
            triple(fmt(temporal, "我") + req + "你" + r.choice([pred + mark, askpair])),
            stem + "_request",
        )
    yield triple(fmt(when, "你") + req + "我" + pred + mark), "inverse_request"
    yield (
        triple(
            when
            + p(
                "谁出的题|谁在让谁算|谁叫谁计算|这道题是谁提的|是我让你算还是你让我算|题是谁出的|刚才是谁给谁出的题|这题是谁问的|是谁要谁做题|谁在出题|谁请谁算|要求谁算题的是谁|我出的题还是你出的题|是谁让谁算的|我问你还是你问我|是你让我算还是我让你算|谁让谁做的|算式是谁提的|是谁在问谁|是谁出的这道题|谁让谁算|这道题是你出的还是我出的|是谁给的算式|是你出的题还是我出的题|是谁在出题|我让你算还是你让我算|谁想让谁算题|刚才的出题人是谁"
            )
        ),
        "request_owner",
    )
    q = p(
        "什么|啥|哪道题|哪个题|哪个算式|哪一道|啥题|什么题|哪两个数字|哪道算式|什么式子|啥数|什么数字|哪一题|啥玩意儿"
    )
    yield (
        triple(
            fmt(when, "我")
            + req
            + "你"
            + p("算|算|算的|求|算了|计算的|去算|解|回答|做|做的|解的")
            + q
            + p("||来着|呢|了|来着呀|啊|呀喵")
        ),
        "prior_formula",
    )
    yield (
        triple(
            when
            + p(
                "那个算式|我那道题|那道算式|题目|题干|我给你的题|我提的算式|原题|上个算式|题|我出的题|算式|这道算式|我刚才的题"
            )
            + p(
                "是什么|是啥|是什么来着|呢|你记得吗|还记得吗|是哪道|是哪道来着|能再说说吗|说来听听|能复述一下吗|说一遍|能重复一下吗|怎么写的|你还记得么|记得不|还记不记得"
            )
        ),
        "prior_formula",
    )
    yield triple(p("他|她|我|他们|同事|哥哥|小张|别人|同学") + when + pattern), "other"
    yield (
        triple(
            p(
                "听说|他说|她问我|请重复|复述|照着说|只重复|小红问|翻译|我想知道他是不是|别人说|如果我说|假如我问|我刚听见"
            )
            + p("|：|，")
            + who
            + pattern
        ),
        "other",
    )
    yield (
        triple(
            when
            + p(
                "算了|算了算了|别算了|不算了|算了吧|算啦|算了呀|算了别算了|先不做|这事就算了|我算了|我是说算了|算了不问了|算了不用算了|就算了|就这样吧|那算了|你算什么|打算做啥|你想好了没|你呢|你在想什么|你做什么|你要不要做|现在算|你认真算一下吧|那你就做嘛|计算一下|算啦算啦|翻译好了么|你吃了吗|你打算了吗|你打算怎么做|你说了吗|你睡了吗|想没想我|你了解我么|你明白了吗|你听懂了没|你算哪位|你收到没|你听到了吗|懂没懂|你说完了吗|回答我|你考虑好了么|你做饭了吗|你作业写完了么|你看过我写的程序吗|你刚才说了什么|是什么题材|你喜欢你自己吗|你爱自己吗|我让你爱自己了吗"
            )
        ),
        "other",
    )
    yield (
        triple(
            who
            + when
            + p(
                "打算|要不要|去不去|想不想|需不需要|应该|可以|愿不愿意|要|愿意|要不要帮我|还想|想不想帮我|要不要自己|想|想去|能不能帮我|愿意帮我|肯不肯|能不能|先"
            )
            + pred
            + p("|吗|嘛|吧|一下|呢|好不好|呗|么|了嘛|了么|了没|了没有")
        ),
        "other",
    )
    yield (
        triple(
            when
            + p("你|你自己|你会|你能|你现在|你能不能|你喜欢|我|我很|她|猫猫")
            + p(
                "算不算聪明|算人吗|算什么|打算怎么做|算是朋友吗|就不算了|打算吃什么|帮我取消|是不是要睡了|爱自己吗|你爱不爱我|说谁呢|你怎么了|没叫你算|没说让你算|没要求你做|没让你算|算是喜欢吗|算喜欢你吗|想算你就算|别算嘛|说算了|自己看着办"
            )
        ),
        "other",
    )


def dataset(seed):
    r = Random(seed)
    old = previous(185342)
    excluded = {s for group, held in old for s in held}
    # Exclude diagnostic wordings even when generated naturally.
    from .reference_probes import TASK_DEV

    excluded.update(TASK_DEV)
    rows = {}
    conflict = set()
    for _ in range(6750):
        for t, k in draw(r):
            if t in excluded or not 1 <= len(t) <= LIMIT or t in conflict:
                continue
            if t in rows and rows[t] != k:
                conflict.add(t)
                del rows[t]
            else:
                rows[t] = k
    held = set(r.sample(sorted(rows), 3500))
    fresh = {(s, r.choice(PHASES)): (k, "none", "none") for s, k in rows.items()}
    avoid = {t for group, _ in old for t, ph in group}
    held -= avoid
    return (*old, (fresh, held))


def run(seed=507146):
    torch.set_num_threads(2)
    torch.manual_seed(seed)
    streams, counts = prepare(dataset(seed), CHRONOLOGY)
    learn(
        JointTurn.extend(PARENT, CHRONOLOGY),
        streams,
        [0.055, 0.05, 0.04, 0.08, 0.05, 0.045, 0.03, 0.03, 0.11, 0.09, 0.14, 0.28],
        seed,
        5300,
        0.00032,
        NAME,
        counts,
        [
            Path(__file__).name,
            "joint_actor_fit.py",
            "joint_turn_fit.py",
            "joint_turn.py",
            "reference_probes.py",
        ],
        PARENT,
        logfreq=1060,
        teacher=JointTurn.load(PARENT).requires_grad_(False),
    )


if __name__ == "__main__":
    run()

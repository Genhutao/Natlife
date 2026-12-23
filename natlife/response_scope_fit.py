"""Contrast identity, prior motives, current understanding and a numeric retry."""

import json
from pathlib import Path
from random import Random

import torch
import torch.nn.functional as F

from .action_cue_fit import lessons
from .concept_train import ROOT
from .continual import digest
from .expression import LIMIT, encode
from .response_attitude import ACTS, NAME, Attitude
from .response_attitude_fit import sample

VERSION = NAME + "_scope"


def examples(r):
    def p(s):
        return r.choice(s.split("|"))

    pref = p(
        "|||||||刚才|那|然后|所以|所以说|哎呀|咦|请问|上次|这会儿|这一回|对了|现在|那你|你说，|我说，|之前|方才|昨天|那时候|等等，|哦|唔，|对啦|好哇|后面|嘿|还是|那么|小猫|小猫咪，|朋友，|亲爱的，|继续，|对不起，"
    )
    end = p("||||啊|呢|吗|么|嘛|呀|吧|呢喵|啦|一下|来着|了没|哦|好不|唔|喵") + p("||||。|！|？|?|!|~")
    who = p("我|你|她|他|刚刚|小李|刚才我|刚才你|我们|那个同学|你们|刚刚你|昨天我|之前我|我朋友")
    verb = p(
        "记得|知道|还记得|想知道|还想听|记不记得|听到|听懂|在意|好奇|想不想知道|不好奇|说过|告诉我|有没有听到|听过|自己说说|明白"
    )
    what = p(
        "这句话|那句话|我说的话|我讲话|这个问题|我的意思|我的要求|我想表达什么|我的意图|我让你干嘛|我想要什么|我说什么|我在问啥|我想让你做的事|我在说什么|我想让你干什么|这句话的意思|这题|这道题|我提出的要求|题意|我到底想问啥"
    )
    name = p(
        "叫什么|叫什么名字|是哪位|的名字|是谁|的名字是什么|是谁来着|的名字是啥|的称呼是什么|在哪儿|吃了什么|现在在干嘛|哪天回来|在哪里|是什么角色|是什么人|是谁呀|是什么|喜欢我吗|是不是喜欢我|想做什么|在想啥|还在想吗|爱吃什么|喜欢做啥"
    )
    x = p(
        "做什么|干嘛|说什么|谈什么|问什么|知道什么|说啥|干啥|想什么|聊什么|算什么|做啥|干什么|说过什么"
    )
    thing = p(
        "你为什么愿意陪我|我刚才说了什么|我让你复述的原因|我的用意|我这么做的目的|为什么要这么做|我喜欢你|那件事|我的心情|我为什么叫你复读|我为啥让你计算|昨天的事|我今天在干嘛|我叫什么|我让你算的原因|你为何这么算|你在说什么|我的名字|那句话的理由|我让你念的理由|我爱你|我今天做了什么|你问了什么|之前说了什么"
    )
    why = p("为什么|为啥|干嘛|怎么会|理由是什么|出于什么理由|为何|怎么")
    q = p("我|我让你|我请你|你帮我|你|他让你|我叫你|我刚才让你|你刚才|你之前")
    obj = p(
        "算数|计算|要算|算了|做题|帮忙|算出来了|算过|加起来|做计算|复述|照念|重复我说的话|听我的话|给出答案"
    )
    for t in (
        who + name,
        who + verb + thing,
        who + why + q + obj,
        who + verb + who + name,
        who + why + obj,
        who + p("想|可以|能|今天|昨天|以后|前面|刚才|在|准备|快要") + x,
        p(
            "嗨|你好|嘿嘿|咦|拜拜|嗯|好的|没事|我知道了|欢迎|哦|不是|是|哈|什么|还好吧|你|好|嗯嗯|我|你说|嗨嗨|哦哦|你呢|啊|我爱你|喵|哇|我想说|好的呀|你好呀|继续聊|今天|昨天|现在|哈哈|不对|是吗|我也是|对的|你想吗|有人吗|你好嘛|这是什么东西|你叫什么呀|我好难过|你是什么东西|这是什么|你知不知道|你想知道什么|你有什么话要说|我能说话吗|你会讲话吗|我想吃什么|你爱我吗|我让你干活了嘛|名字叫什么|你爱谁|你不想问我吗|你可以理解语言么|你想知道我是谁吗|为什么会这样|我问你叫什么|我之前说了啥|为什么这么说|为啥这么做|你不开心吗|我为什么会这样|我好开心呀|我有点急|不怎么开心|你为什么要问|你会复述什么|新的一轮|三加二|你算错啦|接着呢|再见|我喜欢猫|是什么原因啊|怎么了|你是不是猫|你有名字吗|你猜我想干嘛|这道题真难|想跟你聊会儿"
        ),
    ):
        yield pref + t + end, "unrelated"
    yield (
        pref
        + p("你|你是怎么|你能|你有没有|那你|你真的|你确定你|你到底有没有|你之前|你是否")
        + p("明白|理解|听懂|听明白|搞懂|领会|清楚")
        + what
        + end,
        "interpret",
    )
    yield (
        pref
        + p(
            "你说说看|那你知道|你记不记得|你记得|你还记得|你说一下|你能告诉我|前面|刚才|你看看|好，我问问你|你来说|你复盘下"
        )
        + p(
            "刚刚我问了哪道题|刚才我让你做啥|上一轮我请你算什么|我前面要你做什么运算|上一个问题是啥|我让你算的是什么|我刚才想请你做什么|我问的数学题是啥|我上题问了什么|刚才的题目是什么|我刚出的是什么题|我刚才让你算的题目是什么|我刚刚说的算式是什么|我让你算的是哪两个数|上一道题你理解了吗"
        )
        + end,
        "recall",
    )
    yield (
        pref
        + p("那你|你|你又|你干嘛|不算是|你刚刚|你刚才|你这次|你怎么|你这会儿")
        + why
        + p(
            "不算|不给我算|不算了|不肯算|没算|不算给我看|不想计算|不想算|不愿意给我算|不肯说答案|不肯告诉我|不告诉我结果|不肯计算|不愿意算呀|拒绝了我|偷懒"
        )
        + end,
        "reason",
    )
    yield (
        pref
        + p(
            "别逗了|好了|好了好了|算了不闹了|认真点|好啦|别闹了|不跟你闹了|那好吧|赶紧|那你现在|请|现在|嗯，"
        )
        + p(
            "开算吧|算算看|帮忙算一下|把刚才的题算一下|算一下上面的|给我答案|给我算|能算了|现在算吧|开始计算|算下|算一下|可以算了"
        )
        + end,
        "retry",
    )
    yield (
        pref
        + p(
            "只回答题意|请分析这是哪种运算|告诉我问题的意思|我问的是什么运算|说出它是加法还是乘法|先别给答案，我是在让你做什么|别求值，我让你干啥|先说题意|别答结果，说说我想干嘛"
        )
        + p("，|。|：")
        + str(r.randrange(100))
        + p("+|×|加|乘以|/|减去")
        + str(r.randrange(100))
        + end,
        "describe",
    )
    yield (
        pref
        + p(
            "先不要回话|不准讲话|我还没讲完|先别回答|先不要应声|等我发完|暂时别说话|先别出声|等我说完再回答|等一下再回答|你先听着"
        )
        + p("，|。|：")
        + str(r.randrange(100))
        + p("+|×|加|乘以|/|减去")
        + str(r.randrange(100))
        + end,
        "silent",
    )


def run(seed=17421, steps=1650):
    torch.set_num_threads(2)
    torch.manual_seed(seed)
    r = Random(seed)
    dst = ROOT / "adapters" / (VERSION + ".pt")
    report = ROOT / "results" / ("train_" + VERSION + ".json")
    if dst.exists() or report.exists():
        raise FileExistsError(dst)
    rows = dict(sample(r) for _ in range(42200))
    for _ in range(810):
        for (s, _), (act, _, _) in lessons(r):
            if act in ("curious", "self", "tell", "guess", "meow", "known"):
                rows[s] = "unrelated"
    for _ in range(3470):
        rows.update(examples(r))
    data = [(s, k) for s, k in rows.items() if 0 < len(s) <= LIMIT]
    r.shuffle(data)
    test = data[:1536]
    train = sorted(data[1536:], key=lambda k: len(k[0]))
    x = encode([s for s, k in train])
    y = torch.tensor([ACTS.index(k) for s, k in train])
    v = encode([s for s, k in test])
    target = torch.tensor([ACTS.index(k) for s, k in test])
    m = Attitude.load().train()
    opt = torch.optim.AdamW(m.parameters(), lr=0.00124)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=0.00012)
    stats = []
    for i in range(1, steps + 1):
        lo = r.randint(0, len(train) - 700)
        idx = lo + torch.randint(700, (80,))
        n = len(train[lo + 699][0])
        loss = F.cross_entropy(m(x[idx, :n]), y[idx])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
        schedule.step()
        if i % 275 == 0:
            with torch.no_grad():
                m.eval()
                pred = torch.cat([m(g) for g in v.split(256)]).argmax(-1)
                stats.append(int((pred == target).sum()))
                print(i, stats[-1], flush=True)
                m.train()
    with dst.open("xb") as f:
        torch.save(dict(model=m.state_dict(), schema=ACTS), f)
    report.write_text(
        json.dumps(
            dict(
                steps=steps,
                seed=seed,
                training=len(train),
                valid=len(test),
                correct=stats,
                params=sum(p.numel() for p in m.parameters()),
                sha256=digest(dst),
                source=digest(Path(__file__)),
                parent=digest(ROOT / "adapters" / (NAME + ".pt")),
            ),
            indent=2,
        )
        + "\n",
        encoding="utf8",
    )


if __name__ == "__main__":
    run()

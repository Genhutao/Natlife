"""Learn what a speaker is testing independently of the request in the same utterance."""

import json
from pathlib import Path
from random import Random
from time import monotonic

import torch
from torch.nn import functional as F

from .concept_train import ROOT
from .continual import digest
from .purpose import LIMIT, MOTIVES, PHASES, SCHEMA, Purpose
from .purpose import NAME as PARENT
from .purpose_fit import TOPICS, course, pack, phrase, score

NAME = "n1_purpose_joint"

EXTRA = {
    "speed": "反应快慢|解题有多快|回答的效率|你回得有多快|你是快是慢|你算得多慢|你回的快慢|算题速度|你的反应时间|你能有多快|谁比较快|谁最快|你快不快|谁更快|你的计算耗时",
    "meaning": "你明白题目吗|你能读懂题意吗|你能不能搞明白|你懂这串字的意思不|你的理解水平|你能不能看懂题|你能不能领会含义|你能明白问题吗|能不能听懂我的话|你理解不理解这道题|听懂了多少|你会不会意会|你能否读懂要求",
    "choice": "你能不能自己拿主意|你自己想怎么选|你会不会有自己的想法|你自己有没有主意|你是不是会自己选|你自己选什么|你有多自主|你能不能自己选|你会不会自己打算|你会不会做出选择|你的自主性|你自己的意愿如何",
    "precision": "答案究竟对不对|结果对不对|你能不能逐字逐句复述|能否按我的要求来做|你是不是一字不差地念出来|你有多准确|你能不能原样念一遍|你能不能把那句话原封不动地读出来|你念得对不对|你能不能把字按原样重复一遍|算没算准|你复述得准不准",
    "memory": "你会不会把刚才说的忘掉|你会不会忘了那件事|你还想不想得起来|你还记不记得之前的东西|你会不会忘掉前一句|你是不是把前面的事忘了|记忆好不好|你会忘记几分钟前的话吗|你忘了哪几句|你会不会把这茬忘了|记忆|记性",
    "attention": "你是不是还在听我说|听的时候有没有分心|你有没有仔细看我的话|你在听吗|你在不在听我讲话|你能不能专心|你有没有在看我说什么|你是否在听我说|你专不专心",
    "response": "你会怎么接招|你怎么接茬|你打算回什么|你的表现会怎样|你要怎么反应|你下句会怎么说|看你会有何反应|你答什么|你会怎么回话|你怎么说|你会接什么话|你会怎么回答我",
    "trial": "做实验|考考你|搞个测试|出个小测验|测试|试一试你|小实验|检验你一下|考你玩|测验|试试你",
    "playful": "逗你一下|逗你笑|开个玩笑|调戏你一下|和你玩闹|捉弄你|开玩笑|开个小玩笑而已|闹着玩|跟你玩玩",
    "companionship": "多聊几句|多跟你待会儿|找你聊聊天|找人聊会儿|和你多聊会儿|有人陪我|有个人跟我说说话|有人听我说说话",
}


def episodes(r):
    def c(s):
        return r.choice(s.split("|"))

    def subject(key):
        return c(TOPICS[key]) if key in TOPICS and r.random() < 0.50 else c(EXTRA[key])

    def motive(key):
        if r.random() < 0.24:
            return phrase(r, key)
        if key not in TOPICS:
            return c("想|打算|想要|希望|想|想|想|想|想|") + subject(key)
        return c(
            "想看|在试|想知道|在测|想观察|试试|看看|想看看|想了解|想弄明白|测测|想弄清楚|想确认|想验证|想测试|好奇|在看|想看一下|希望知道|考考|想瞧瞧|在考"
        ) + subject(key)

    k, h = r.sample(MOTIVES[1:], 2)
    aim, old = motive(k), motive(h)
    x, y = subject(k), subject(h)
    pre = c(
        "||||||||刚才|我其实|实际上|我|其实|我主要|我之前|我只是|我刚才|之前|刚刚|一开始|我当时|我本来|我这次|我只不过|我是|我的本意是|我单纯是|我不过是|我就是|说到底我"
    )
    stop = c("|||||。|嘛|啊|吗|呀|呀？|诶|吧|而已|罢了|啊！|？|呢|来着|啦|，懂不懂|！|。|~")
    pause = c("，|，|，|。|；| |，|，|、|，|")
    no = c(
        "并不是|哪儿是|没有|并没有|我没|我从没|绝不是|真不是|压根不是|不是|不在乎|可不是|不是为了|跟这个没关系，并非|不关心|没说要|根本没在|哪是|不是在|并不想|并不打算|又不是|不是想|不打算|不是要|才不是"
    )
    neg = no + r.choice([old, y, y, old])
    alt = r.choice(
        [
            neg,
            c("跟|和|这跟|这和|我的问题跟") + y + c("没关系|无关|完全无关|关系不大"),
            c("哪来什么|哪有什么|哪是什么|我才不管") + y + c("呀|呢|啊|了|"),
        ]
    )
    yes = c(
        "而是|而是想知道|我更想知道|就是|只是|只是想看|我关心的是|我只想知道|我是|而是想|我其实是|我在意的是|是|事实上是|就是想看|我只是|我就是|主要是"
    ) + r.choice([aim, x, x, aim])
    role = r.choice(PHASES[1:])
    task = (
        str(r.randrange(1, 999999)) + c("+|×|÷|-|乘以|除以|加|减去|*|加上|/") + str(r.randrange(1, 9999))
    )
    query = (
        c(
            "|||问题是|有一道题|你听好|算式是|你看啊|想问你|请问|听听看|就问一句|明白题目就行|先不要求结果|不说答案|先别给我答案|先别求值|不用真的算|不要说结果|别算出来|先别算|听懂就行|不用做题|不必回答|你可以不做|给你个例子|随便你做不做|不必算"
        )
        + c("||：| |，")
        + task
        + c(
            "|的答案是啥|等于多少|等于几|是多少|怎么算|呢|，听懂了吗|，听懂就行|，理解即可|，先不用给我答案|，别求值|，你算吗|，你可以拒绝|，要不要算由你决定|，先别计算|，这是什么题|，想不想试试"
        )
    )

    def row(s, a="other", m="none", n="none", ph=role):
        return (s + stop, ph), (a, m, n)

    def joint(t):
        return r.choice((query + pause + t, t + pause + query, t, t))

    yield row(pre + aim, "state", k)
    yield row(joint(pre + aim), "state", k)
    yield row(joint(pre + neg), "deny", n=h)
    yield row(pre + alt + pause + yes, "replace", k, h)
    yield row(
        c("我看重的|我的重点|要紧的|我在意的|目的|我关注的|我关心的|我的用意|我问这个|我本来|我这么问|")
        + c("不是|并非|根本不是|可不是")
        + y
        + pause
        + c("而是|而是想看|只是|是|想知道的是|是想知道|是为了|在于|想看的只是")
        + r.choice((x, aim)),
        "replace",
        k,
        h,
    )
    yield row(
        joint(pre + aim + pause + c("而不是|并不是|不是|而非|不是想|可不是|并非|才不是") + y),
        "replace",
        k,
        h,
    )
    yield row(
        joint(
            c(
                "如果我|假设我|假如说我|我也许|我可能|你假设我|如果只是|我要是|比方说我|或许只是|说不定我|要是我|我如果"
            )
            + aim
            + c("||呢|会怎样|的话|呢？|怎么办|会不会不同|又怎么样")
        ),
        "suppose",
        k,
    )
    yield row(
        joint(
            c(
                "他说|小林说|邻居说|同学觉得|朋友说|她说|姐姐告诉我|她说她|我同事认为我|小张怀疑我|朋友觉得我|我室友说|另一个人说他|老师说他|我哥说他|妈妈说她|有人觉得我|我姐以为我|他猜我|小鹿说自己"
            )
            + c("|只是|其实是|其实|可能就是")
            + aim
        ),
        "attribute",
        k,
    )
    yield row(
        joint(
            c(
                "你是以为|你是不是觉得|你真的以为|你在猜|难不成你认为|难道你觉得|你该不会认为|你以为|你猜|你怀疑|你是认为|你是不是以为|所以你的意思是|你觉得"
            )
            + c("我|我只是|我刚才|我出题是为了|我刚刚是|我就是|我其实是")
            + aim
            + c("吗|嘛|么|对吗|对不对|吧|是吗|？|吗？")
        ),
        "check",
        k,
    )
    yield row(
        c(
            "那|所以|那么|你知道|那你知道|那你说|想起来|记不记得|你可知道|你记得|还记得|你能说说|你说说|你想起来|你还想得起来|你可以讲讲|你知道不知道|所以说|你说|你倒是说说||"
        )
        + c(
            "我|我当时|当初我|我那会儿|我最开始|我出题|我刚才|我当初|我那时|我问这个|我提问|我叫你答题|我说这话|我出这题|我叫你做题|我问你"
        )
        + c(
            "到底是想干什么|原本想干嘛|是为什么|本来想干嘛|用意何在|想干啥|到底想干嘛|究竟想干啥|想测你啥|为什么叫你做这个|为啥让你那么做|是在考什么|的动机是什么|为什么要这么说|想测试什么|想考你什么|想试试什么|的真正理由|究竟为什么要这么做|干吗要让你这样做"
        )
        + c("|||吗|了没|了嘛|没|了吗|了没有|吗？"),
        "recall",
    )
    yield row(query)
    yield row(
        c(
            "复读：|复述：|只重复|重复一下：|跟着读|模仿我说一句|读出这段话|这句话是什么意思|他让我念|用英文说|把这句话翻成英语：|请改写|翻译成中文|原样照念|照着写"
        )
        + c("“|「|：| |")
        + pre
        + aim
        + c("”|」|")
    )
    yield row(
        c("这次|听说|之前|昨天|我只是|我刚刚|我|所以我|原来我|其实我|我当时|我出门时|")
        + "想知道"
        + c(
            "你吃什么|你的名字|你的年龄|明天的天气|你读过什么书|我昨天跟谁见面了|你为什么不帮我算|你上次的答案|你为什么算错|我为什么说错了|你喜欢什么|今天几点|你什么时候下班|猫怎么叫|我是否想太多|她怎么回复|我们什么时候出发|我有没有记错|昨天聊了啥|我昨天干什么去了|你自己有什么爱好|我算对了没|是谁在说话|现在几点了|你有没有记住我的名字|你是哪个模型|我们会不会迟到|我昨天跟谁吃的饭|谁跟我喝的汤|我们谁比较快|朋友在不在听|你为什么这样说|你的想法|这两件事里的哪一个先发生|他会不会忘了"
        )
    )
    yield row(
        c(
            "如果我|假如我|本来我|我在想|你说我|我是不是|我不知道|以前我|我有时候|我就是|我还|有谁|要是我|我在|你|他|我|她|你会不会|你为什么"
        )
        + c(
            "没懂你说什么|说话慢|理解错了|也听懂了|能做这道题|忘了做题|忘不掉这件事|猜错了怎么办|会记错|没有听到|念得不对|说话很快|生气了|回答错了|听错了|理解很慢|怎么这个反应|记不太清楚了|很想你|有自己的想法|速度太快|想听听歌|选择困难|知道我为什么难过吗|知道我为什么哭吗|我喜欢谁|想问你个问题|要去做实验|不喜欢你这样说话|算得太慢|会不会很孤单"
        )
    )
    yield row(
        c("你|那你|现在你|所以你|你现在|请问你|那你现在|你还有|你还|那么你|其实你|你到底")
        + c(
            "想问我什么|还想问什么|还有什么要问的|还有什么问题想问|还有什么好奇的|想问什么|有什么想问我的|好奇的是什么|还有啥想知道的|想知道啥|想问点什么|有什么想问的|想知道什么|有什么要问我"
        )
        + c("||呢|吗|没"),
        "inquire",
    )


def combined(seed=849328):
    parent = json.loads((ROOT / "results" / ("train_" + PARENT + ".json")).read_text(encoding="utf8"))
    table = course(parent["seed"])
    prev = set(Random(parent["seed"]).sample(sorted({s for s, p in table}), parent["valid_strings"]))
    old = {s for s, p in table}
    r = Random(seed)
    adds = {}
    used = set()
    for _ in range(5100):
        for pair, key in episodes(r):
            s, ph = pair
            if not s or len(s) > LIMIT or pair in used or s in prev:
                continue
            if pair in table or pair in adds and adds[pair] != key:
                used.add(pair)
                adds.pop(pair, None)
            else:
                adds[pair] = key
    held = set(r.sample(sorted({s for s, p in adds} - old), 3072))
    return table, adds, prev, held


def run(seed=849328, steps=2975):
    torch.manual_seed(seed)
    torch.set_num_threads(2)
    dst = ROOT / "adapters" / (NAME + ".pt")
    report = ROOT / "results" / ("train_" + NAME + ".json")
    if dst.exists() or report.exists():
        raise FileExistsError(dst)
    start = monotonic()
    table, adds, prev, held = combined(seed)
    packs = []
    for rows, split in ((table, prev), (adds, held)):
        val = pack([(k, v) for k, v in rows.items() if k[0] in split])
        train = sorted(
            [(k, v) for k, v in rows.items() if k[0] not in split], key=lambda row: len(row[0][0])
        )
        packs.append((*pack(train), val))
    print([(len(x), len(val[0])) for x, u, y, val in packs], flush=True)
    r = Random(seed)
    net = Purpose.load().train()
    opt = torch.optim.AdamW(net.parameters(), lr=0.00079, weight_decay=0.014)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=0.00012)
    stats = []
    for i in range(1, steps + 1):
        x, u, y, _ = packs[int(r.random() < 0.68)]
        lo = r.randrange(len(x) - 1800 + 1) if r.random() > 0.09 else r.choice((0, len(x) - 1800))
        idx = lo + torch.randint(1800, (96,))
        z = x[idx]
        z = z[:, : int(z.ne(0).sum(1).max())]
        pred = net(z, u[idx])
        loss = sum(
            w * F.cross_entropy(v, t) for w, v, t in zip((1.45, 1, 1), pred, y[idx].T, strict=True)
        )
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        sch.step()
        if i % 425 == 0:
            info = dict(
                step=i,
                seconds=round(monotonic() - start, 2),
                old=score(net.eval(), packs[0][-1]),
                joint=score(net, packs[1][-1]),
            )
            stats.append(info)
            print(info, flush=True)
            net.train()
    with dst.open("xb") as f:
        torch.save(dict(model=net.state_dict(), schema=(SCHEMA, PHASES)), f)
    info = dict(
        seed=seed,
        steps=steps,
        batch=96,
        parent=digest(ROOT / "adapters" / (PARENT + ".pt")),
        parameters=sum(p.numel() for p in net.parameters()),
        stats=stats,
        training=[len(x) for x, u, y, v in packs],
        validation=[len(v[0]) for x, u, y, v in packs],
        sha256=digest(dst),
        source=digest(Path(__file__)),
    )
    with report.open("x", encoding="utf8") as f:
        f.write(json.dumps(info, indent=2) + "\n")


if __name__ == "__main__":
    run()

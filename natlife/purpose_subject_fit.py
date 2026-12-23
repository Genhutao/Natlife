"""Replay short, contrastive agent/object bindings and corrections on top of joint requests."""

import json
from pathlib import Path
from random import Random
from time import monotonic

import torch
from torch.nn import functional as F

from .concept_train import ROOT
from .continual import digest
from .purpose import LIMIT, MOTIVES, PHASES, SCHEMA, Purpose
from .purpose_fit import pack, score
from .purpose_joint_fit import EXTRA, combined
from .purpose_joint_fit import NAME as PARENT

NAME = "n1_purpose_subject"


def more(r):
    def p(a):
        return r.choice(a.split("|"))

    ph = r.choice(PHASES[1:])
    pre = p(
        "|||||我|我只是|只是|就|我是|本来就|我当初|我本来|我不过是|主要|之所以问你就是|我这次|我刚刚|我刚才|我是真的|本来是|之前我|我就是|只是为了|我是想|其实是|当时我|我只是想|我就是要|我其实是|就是|刚才我就|我之所以这么问是"
    )
    e = p("|||||啊|。|吧|啦|呀|罢了|而已|哦|！|了|？|呢|呗|嘛|来着")
    agent = p(
        "他|她|哥哥|我妹妹|小亮|人家|朋友|一位同事|你同事|姐姐|同桌|隔壁班的人|警卫|小灰|她自己|那群人|同事们|他们|路人|我爸|大叔|张三|他俩|老师|小方|老板"
    )
    device = p(
        "设备|我的|他的|她的|电脑|智能汽车|电视机|这个应用|你们公司|这软件|那软件|手机|某个程序|另一个助手|那只鸟|女儿|司机|同学|产品|他们|工具|机器|服务|系统|搜索引擎|网页|应用软件|其他人|我的程序|我们团队|她自己"
    )
    verb = p("测试|验证|试试|检查|考查|考察|评估|确认|测|看|了解|体验|试一试|看看|试验|测量")

    def row(t, a="other", m="none", n="none"):
        return (t + e, ph), (a, m, n)

    def item(k):
        return p(EXTRA[k])

    k, h = r.sample(MOTIVES[1:], 2)
    z = p(
        "响应时间|理解力|反应快慢|准确性|注意力|记忆|正确率|运算速度|响应速度|反应速度|性能|速度|效率|运算能力|解题时间|反应|结果|选择|心情|意愿|记忆力|答题水平|动作|听力|答案|理解能力|计算速度|答题速度|表现|反应时间|表情|手速|计算效率|性能如何|效果"
    )
    target = device + p("的|的|的|那个|在测试时的|实际的|") + z
    yield row(
        agent
        + p("说他|昨天|上午|今天|刚刚|正在|只想|想|打算|已经|在|")
        + verb
        + p("了|了|一下|过|着|")
        + target
    )
    yield row(pre + verb + p("了一下|过|了|了一次||过一次|一下|一下") + target)
    yield row(
        agent
        + p("在|去|昨天|就|正在|已经|刚刚|才|刚才|")
        + "做"
        + p("实验|测验|个测试|了个实验|了测试|一个试验|了一次测试|测试|检查")
    )
    yield row(
        agent
        + p("开始|偷偷|正在|想|打算|要")
        + verb
        + p("下|一下||一回|这次")
        + device
        + p(
            "快不快|在不在听|愿不愿意|会不会照做|会不会记得|怎么回答|有没有认真听|理解了没有|有没有听懂|算得有多快"
        )
    )
    yield row(
        pre
        + p("等|看看|盼着|想看看|想了解|在等|好奇|想知道")
        + agent
        + p(
            "的反应|会不会生气|的回答|多久能做完|会怎么回答|能否记住|能不能听懂|会不会忘记|是否看懂|有没有在听|愿不愿意|是不是听明白了|算得多快|有多快|会怎么做"
        )
    )
    yield row(
        pre
        + p(
            "想看看|想知道|只是看|想了解|在测试|测试|就想看|就看|只想知道|看看|在测|就是想试一下|我想观察|试试|在试|想试试|我想看|想测测|想试"
        )
        + p("你会不会|你能不能|你能否|你可不可以|你是否能够|你有没有|你是不是可以|能不能|你能不能做到")
        + p(
            "把刚才那句话|把短文|把原来的话|把我说的话|把刚才那行字|将前面的句子|将那段话|把整段|把这句话|把我写的东西|将原文"
        )
        + p(
            "不漏一个字|一个字都不差|按原样|一字不落地|逐字|一模一样地|不改一个字|准确无误地|原样|一字不差地|原封不动地"
        )
        + p("念出来|读一遍|复述一遍|重复|复读一遍|背出来|念出来|读出来|再念一遍|复述出来|抄出来|说一次"),
        "state",
        "precision",
    )

    def term(key):
        return (
            p("想看|想测试|在测|想观察|在考|在试|在看|想知道|想看看|测测|看|看看|想考|想考考|试试|")
            + item(key)
            if key not in ("playful", "trial", "companionship")
            else p("想|想要||打算|在") + item(key)
        )

    a, b = term(k), term(h)
    yield row(pre + a, "state", k)
    yield row(
        pre
        + p(
            "不想|没想|并没有|不是|不是想|并非|根本没有|其实没有|才不是|并不是|没有|不是在|没说要|不是为了|压根没|没在"
        )
        + a,
        "deny",
        n=k,
    )
    yield row(
        p(
            "我不是|不是在|我没有|我不是想|没有|不在乎|我没|这不是|并非|我其实没|我真的不是|我真没有|哪来的|哪有什么|哪有|我才没|我压根没|我从没|我的目的不是|我不在意"
        )
        + r.choice((b, item(h)))
        + p("啊，|呀，|呢，|啦，|，|，|，|，|。|嘛，|，|，")
        + p("我只是|我就是|只是|我只|只是想|我只想|其实是|我是在|而是|只是为了|就是|我|我主要是|我真正")
        + a,
        "replace",
        k,
        h,
    )
    yield row(
        p(
            "你知道|你猜|你觉得|你该不会认为|难道你以为|你以为|难道你觉得|你猜想|你是不是在想|你认为|你是觉得|你是否认为|你会觉得|你是不是认为|难道你还觉得"
        )
        + "我"
        + p("只是|刚刚|就是|本来|刚才|当时|主要是|起初|真的是|")
        + a
        + p("吗|嘛|么|吗？|是吧|是吗|对吗"),
        "check",
        k,
    )
    yield row(
        p(
            "他觉得我|老师说他|小李猜我|刚才别人说我|我同学以为我|她解释说她|大哥说我|朋友说我|有人说他|有人说|他说我|她说她|他以为我|我哥哥说我"
        )
        + p("只不过|只是|也许|可能|")
        + a,
        "attribute",
        k,
    )
    yield row(
        p(
            "我可能|假设我|假如我|如果我|你就假定我|我也许|说不定我|就当我|假设我是|我如果|我假如|我要是|我万一|好比我|假如说我"
        )
        + p("原本|不过是|就是|只是||这次|刚刚|刚才")
        + a
        + p("呢|了|呢？|又怎样|会怎么样|的话呢|呢，会怎样|"),
        "suppose",
        k,
    )
    yield row(
        p(
            "想起来|还想得起来|你想起来|你能想起|回忆起来|记起来|你还记得|你能回忆起|你记得|那你想起来|那你能想起|所以你能想起|你还想得起"
        )
        + p("当时我|我刚才|我先前|我那会|我当初|我昨天|以前我|我第一次|我一开始|我当时|我之前|原先我|我")
        + p("为啥|怎么会|干吗|干嘛|为何|为什么|为什么要|为什么会|出于什么目的")
        + p("叫你|请你|让你|要你|来找你|给你|找你")
        + p(
            "做那个|做之前那件事|做这件事情|那么做|重复我的话|做这道题|复述|计算|把那句话念一遍|说一遍|做这种事|做那件事|那样做|回答那个问题"
        )
        + p("没|了吗|没有|了没|吗|了嘛|了没有"),
        "recall",
    )


def dataset(seed):
    base, extra, prev, held = combined()
    seen = {s for table in (base, extra) for s, p in table}
    r = Random(seed)
    add = {}
    for _ in range(2350):
        for (s, p), labels in more(r):
            if len(s) <= LIMIT and s not in seen:
                add[s, p] = labels
    control = set(r.sample(sorted({s for s, p in add}), 1460))
    return ((base, prev), (extra, held), (add, control))


def run(seed=142083):
    torch.manual_seed(seed)
    torch.set_num_threads(2)
    dest = ROOT / "adapters" / (NAME + ".pt")
    report = ROOT / "results" / ("train_" + NAME + ".json")
    if dest.exists() or report.exists():
        raise FileExistsError(dest)
    start = monotonic()
    data = []
    for rows, split in dataset(seed):
        train = sorted(
            [(k, v) for k, v in rows.items() if k[0] not in split], key=lambda row: len(row[0][0])
        )
        data.append((*pack(train), pack([(k, v) for k, v in rows.items() if k[0] in split])))
    print([len(x) for x, u, y, val in data], flush=True)
    net = Purpose.load(PARENT).train()
    r = Random(seed)
    steps = 2125
    optim = torch.optim.AdamW(net.parameters(), lr=0.00064)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(optim, steps, eta_min=0.00007)
    stats = []
    for i in range(1, steps + 1):
        x, u, y, val = r.choices(data, (0.3, 0.3, 0.4))[0]
        lo = r.randrange(len(x) - 1200 + 1) if r.random() > 0.07 else r.choice((0, len(x) - 1200))
        ix = lo + torch.randint(1200, (96,))
        xx = x[ix]
        ps = net(xx[:, : int(xx.ne(0).sum(1).max())], u[ix])
        loss = sum(w * F.cross_entropy(z, t) for w, z, t in zip((1.6, 1, 1), ps, y[ix].T, strict=True))
        optim.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
        optim.step()
        sch.step()
        if i % 425 == 0:
            stats.append(
                dict(
                    step=i,
                    time=round(monotonic() - start, 2),
                    scores=[score(net.eval(), v) for x, u, y, v in data],
                )
            )
            net.train()
            print(stats[-1], flush=True)
    with dest.open("xb") as f:
        torch.save(dict(model=net.state_dict(), schema=(SCHEMA, PHASES)), f)
    info = dict(
        seed=seed,
        parent=digest(ROOT / "adapters" / (PARENT + ".pt")),
        training=[len(x) for x, u, y, v in data],
        validation=[len(v[0]) for x, u, y, v in data],
        parameters=sum(p.numel() for p in net.parameters()),
        sha256=digest(dest),
        source=digest(Path(__file__)),
        stats=stats,
    )
    with report.open("x", encoding="utf8") as f:
        f.write(json.dumps(info, indent=2) + "\n")


if __name__ == "__main__":
    run()

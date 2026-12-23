"""Transfer the same learned writer to varied expression and lexical order.

Local data only. The transfer corpus never requests the alternate vocabulary
or the alternate surfaces from native_encounter. The previous probes informed
the task design and are development diagnostics, not a second blind exam.
"""

import json
from hashlib import sha256
from pathlib import Path
from random import Random

import torch
from torch.nn import functional as F

from .concept_train import ROOT
from .continual import digest
from .native_binding import FIELDS, NAME, ROLES, SLOTS, SPANS, Binder
from .native_binding_lessons import CLOCK, annotated, initial, synthetic
from .native_encounter import CAST, FEELING, HOBBY, KINDS, MEAL, OBJECT, PLACE
from .reading_replay import norm
from .timeline import batch_text

TRANSFER = "n1_native_binding_transfer"


def exercise(r):
    def pick(s):
        return r.choice(s.split("|"))

    def term(data):
        if r.random() < 0.50:
            return r.choice(data[0].split())
        return "".join(chr(r.randrange(0x4E00, 0x9F00)) for _ in range(r.choice((2, 2, 2, 3, 3, 4))))

    def two(data):
        a, b = term(data), term(data)
        while a in b or b in a:
            b = term(data)
        return a, b

    kind = r.choice(KINDS)
    a, b = two(CAST)
    x, y = two(OBJECT)
    l, m = two(PLACE)
    j, k = two(HOBBY)
    f, g = r.sample(FEELING, 2)
    p, q = two(MEAL)
    t, u = r.sample(CLOCK, 2)
    pron = pick("我|我自己|我个人|我本人|咱|我平常|我")
    moment = pick("|||前两天|现在|这一次|今天|那时|那时候|刚刚|前面|刚才|那会儿|当时|最近")
    where = pick("什么地点|哪个屋|哪一个地方|什么地方|哪个房间|何处|哪儿|哪里|哪|哪个位置")
    storing = pick("放|放置|藏|留|搁|收|摆|存|安放|保管|搁置")
    move = pick("放到|拿去|送去|搁到|留在|藏到|挪到|转到|移到|带去|放回|搬去")
    thing = pick("那件|我的|那个|这件|那一个|那份|这个||")
    someone = pick("哪一个人|谁|哪个人|哪位|什么人|谁呀|哪一位|谁啊")
    pre = pick(
        "|||回想了一下，|跟你说一下，|上次说的那件事，|不要忘了，|刚好想起，|说起来，|嗯，|对了，|我是说，|我想起来了，|对了，我记得|大概是这样，|当时，|告诉你个事。"
    )
    ask = pick(
        "||麻烦说下，|你还有印象吗，|顺着刚才那件事想想，|请问|那你说，|记不记得|我想问，|你觉得|好好回忆一下，|凭印象说，|快告诉我，|用一个词，|再问一句，"
    )
    mood = pick("心情|感情|情绪|状态|心态|感受|心里的滋味|心境|感觉")
    query = pick("原话就好|简短些|简单说|只用一个词|只写答案|不必解释|报个名字|只要结论|一个词就行")

    def pack(event, question, key, value, modifier="", also=()):
        field = {"route": "where", "verify": "where", "update": "where"}.get(kind, kind)
        e = pre + pick(event) + pick("。|！|了。|||呢|呀。|来着。|的。")
        q = ask + pick(question) + pick(f"？|呢|来着|你记得吗|呀|，{query}。|？|？|？|啊|嘛|吧")
        return (e, ((field, key, modifier, value), *also)), (q, ((field, key, modifier, ""),))

    target = pick(f"{thing}{x}|{x}|{x}")
    location = pick(
        f"{target}{storing}在{where}|需要找{target}的话该去{where}|想要{x}得往{where}走|哪儿能找到{target}|{moment}{target}在{where}|{target}的具体位置|{x}的去处是{where}|{target}你还记得在{where}吗|找{target}要上{where}|{target}是在{where}{storing}着的|想拿{x}应当去{where}|取{x}应该往{where}去|{x}，可以到{where}找|{target}最后{storing}在什么位置|到{where}才能拿回{target}"
    )
    if kind == "where":
        return pack(
            f"{target}我{move}{l}了|{x}已经{storing}在{l}了|{target}，我给它{move}{l}去了|{target}一直{storing}在{l}|在{l}那儿我{storing}了个{x}|{l}有你想找的{x}|要找{target}就去{l}|{x}呀，去{l}就能看到|{l}那边有{x}|{storing}{x}的地点叫{l}",
            location,
            x,
            l,
        )
    if kind == "verify":
        proof = pick(
            "我刚查了|我亲自确认了|实际看到|核对过了|后来才弄明白|我去看过了|现场看才发现|找过之后才确定|后来才知道|仔细一查"
        )
        claim = pick("传言|听人说|一开始以为|听闻|之前猜|最早听朋友说|原来听说|猜想")
        return pack(
            f"{claim}{x}在{m}，{proof}在{l}|{x}，{claim}在{m}，但{proof}其实在{l}|{proof}{x}在{l}，{a}还以为在{m}|{x}经确认在{l}，{m}只是猜测",
            f"{location}|最后确认的{x}位置是{where}|{x}到底被证实在{where}|{x}真实位置在哪|确认后{target}的地点",
            x,
            l,
        )
    if kind == "update":
        return pack(
            f"{x}从{m}{move}{l}了|{x}已不在{m}，我把它{move}{l}了|不要再去{m}，{target}昨天{move}{l}了|{m}已经找不到{x}了，改{storing}在{l}|{target}本来{storing}在{m}，后来又{move}{l}了|{target}我{move}{l}了，原来是在{m}",
            f"{location}|按最后的信息，{location}|现在要找{x}去哪儿|更新以后{location}",
            x,
            l,
        )
    if kind == "route":
        together = pick("在一块|挨着|在一起|紧挨|就在旁边|放在一起|靠在一起")
        return pack(
            f"{x}就在{y}边上；{y}放在{l}|{x}和{y}{together}，{y}的位置是{l}|{y}在{l}，{x}就在{y}旁边|{l}里有{y}，{x}同{y}{together}|{y}放在{l}呢，我把{x}也{storing}在它旁边",
            location,
            x,
            l,
            also=(("where", y, "", l),),
        )
    if kind == "meal":
        eating = pick("吃|点|买来吃|吃过|吃下|吃了|吃到")
        return pack(
            f"{t}{pron}{eating}{p}|{t}的饭是{p}|{t}那一顿{pron}选了{p}|{t}我的主食是{p}|{t}跟{b}一起{eating}{p}|{pron}{t}{eating}的是{p}，{u}是{q}|{t}我{eating}一份{p}",
            f"{t}我{eating}什么了|{pron}{t}吃的是哪种食物|{t}我点的是什么|{t}吃的什么东西|{t}我吃过啥|{t}我的饭菜是什么|{pron}{t}吃了哪一样",
            t,
            p,
        )
    if kind == "emotion":
        emotion = pick(f"有点{f}|有些{f}|挺{f}的|非常{f}|比较{f}|感觉{f}|特别{f}|好{f}|相当{f}|颇为{f}")
        return pack(
            f"我有些{g}，相比之下{a}显得{emotion}|听{a}自己讲{emotion}，我呢却很{g}|{a}说他自己{emotion}|{a}的{mood}是{f}，我的是{g}|尽管我很{g}，{a}倒是{emotion}|{a}心里{emotion}，我的{mood}是{g}|我{moment}感到{g}，{a}表现得{emotion}",
            f"{a}{moment}的{mood}怎么样|单独说说{a}的{mood}|{a}，概括一下他的{mood}|{a}{moment}什么{mood}|只谈谈{a}，{mood}如何|一个词形容{a}的{mood}|{a}心里怎么想的|用一个词说说{a}的{mood}",
            a,
            f,
        )
    if kind == "parcel":
        taking = pick("接受|接手|收下|拿到|得到|收着|收到了|保管|拿着|接过")
        return pack(
            f"由{a}替{b}保管{x}|{x}是{a}从{b}那儿拿来的|{b}把自己的{x}给了{a}|{x}从{b}转给了{a}|{a}负责收好{b}的{x}|{b}请{a}收下{x}|替{b}保存{x}的叫{a}|{b}把{x}送给{a}了|{a}替{b}拿着{x}",
            f"{taking}{x}的是{someone}|{someone}{taking}了{x}|{thing}{x}到{someone}手里了|{someone}替人收着{x}|{x}是{someone}接收的|负责{taking}{x}的人叫什么|拿了{x}的那个人叫啥",
            x,
            a,
        )
    if kind == "heard":
        return pack(
            f"{x}在{l}的消息是{a}传出来的|{a}告诉我说{thing}{x}{storing}在{l}|{a}说{thing}{x}在{l}|说{thing}{x}{storing}在{l}的人叫{a}|{x}就在{l}，据说是{a}说的|最早提到{x}在{l}的是{a}|关于{x}在{l}的事，{a}最先告诉我的",
            f"有关{x}在{l}的消息来源是{someone}|{someone}把{x}在{l}的事告诉我|说{x}在{l}的消息来自{someone}|{someone}提及{x}和{l}|提到{x}{storing}在{l}的是{someone}|{x}和{l}是{someone}最先提到的",
            x,
            a,
            l,
        )
    if kind == "scene":
        return pack(
            f"{a}由你负责出演，我来扮{b}|本场{b}交给我，{a}给你演|{a}是你演的角色，{b}才是我|故事中的你叫{a}，我叫{b}|剧本里{a}是你，{b}是我|我拿到的角色是{b}，你拿到{a}|{b}归我演，{a}由你来演",
            f"你的角色分配是什么|演戏时你扮的是{someone}|你分到的人物叫什么|戏里让你演的角色叫啥|轮到你扮{someone}|给你安排的人物是{someone}|你的戏中身份是{someone}",
            "",
            a,
        )
    if kind == "intention":
        idea = pick("打算|准备|有意|考虑|说想|想着|计划|提议去|准备去|打算要")
        return pack(
            f"{a}{idea}{j}，{b}在{k}|{b}已经开始{k}，{a}{idea}{j}|{j}是{a}的计划，{b}已经{k}了|{b}开始{k}了，{j}是{a}的打算|{a}只是在考虑{j}|说到{j}，那只是{a}的一个计划",
            f"是{someone}{idea}{j}|{idea}{j}的那个叫什么|{someone}提出{j}|{j}是{someone}的计划|有{j}这个想法的人叫啥|{someone}{idea}要{j}",
            j,
            a,
        )
    if kind == "preference":
        idle = pick("有空|没事的时候|空闲时|闲着|空下来|休息时|有时间时|休假的时候|闲的时候|周末")
        like = pick("喜欢|爱|钟意|乐意|最喜欢|最爱|更愿意|最想|偏好|喜欢去|最乐意")
        return pack(
            f"{pron}{idle}{like}{j}|{idle}，{pron}的最爱是{j}|说到兴趣，{pron}偏爱{j}|{idle}喜欢做的事情就是{j}|非得选个爱好，{pron}会选择{j}|{pron}{like}{j}，{b}更喜欢{k}|{b}经常{k}，{pron}还是{like}{j}",
            f"我{idle}{like}干啥|{idle}我都{like}做什么|我的兴趣是什么|平时我{like}干什么事情|{pron}最大的爱好|{pron}{idle}最爱哪种活动|{idle}我一般爱做啥",
            "",
            j,
        )
    return pack(
        f"{j}挺轻松，{k}费力多了|做过{k}就累坏了，{j}倒还好|{k}费劲，{j}不怎么累|{j}能省下不少力气，{k}就很耗体力|试过两样以后，{k}更吃力，{j}容易些|要说不那么累的还是{j}，而{k}特别累",
        "精力不足选哪样会好些|不想累到自己，我得选什么|想少费点力气，你觉得哪个好|我力气小照之前的反馈怎么选|体力有限的话选什么合适|我想挑轻松的，选什么|哪种体验省力",
        "",
        j,
    )


def train(steps=7500, seed=409141):
    torch.set_num_threads(1)
    r = Random(seed)
    torch.manual_seed(seed)
    path = ROOT / "adapters" / (TRANSFER + ".pt")
    if path.exists():
        raise FileExistsError(path)
    parent = ROOT / "adapters" / (NAME + ".pt")
    saved = torch.load(parent, map_location="cpu", weights_only=True)
    seen = set(saved["examples"])
    net = Binder.load().train()
    opt = torch.optim.AdamW(net.parameters(), lr=0.00058, weight_decay=0.009, foreach=False)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=0.000035)
    log = []
    n = correct = 0
    for step in range(1, steps + 1):
        lessons = (
            [exercise(r) for _ in range(15)]
            + [synthetic(r) for _ in range(6)]
            + [initial(3 * step + i, seed) for i in range(3)]
        )
        rows = [annotated(row) for match in lessons for row in match]
        texts, gold = zip(*rows, strict=True)
        seen.update(sha256(norm(t).encode()).hexdigest() for t in texts)
        ids = batch_text(texts)[0]
        ids.masked_fill_((torch.rand(ids.shape) < 0.043) & (ids >= 8), 3)
        target = torch.tensor(gold)
        mode, kind, span = net(ids)
        cls = F.cross_entropy(mode, target[:, 0]) + F.cross_entropy(
            kind.flatten(0, 1), target[:, 1:3].flatten()
        )
        loss = cls + 3.5 * F.cross_entropy(span.flatten(0, 1), target[:, 3:].flatten())
        # Paired semantic agreement on the first address. The writer also
        # learns to retain a second assertion absent from the question.
        fields = kind[:, 0].softmax(-1)
        loss += 0.27 * (fields[::2] - fields[1::2]).square().sum(1).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1, error_if_nonfinite=True)
        opt.step()
        sched.step()
        pred = torch.cat((mode.argmax(1)[:, None], kind.argmax(2), span.argmax(2)), dim=1)
        correct += int((pred == target).all(1).reshape(-1, 2).all(1).sum())
        n += len(lessons)
        if step % 250 == 0:
            log.append(dict(step=step, complete=correct, n=n, loss=round(float(loss.detach()), 6)))
            print(log[-1], flush=True)
            n = correct = 0
    meta = dict(
        name=TRANSFER,
        steps=steps,
        seed=seed,
        seen=len(seen),
        ledger=sha256("".join(sorted(seen)).encode()).hexdigest(),
        parent=digest(parent),
        sources={**saved["meta"]["sources"], Path(__file__).name: digest(Path(__file__))},
        log=log,
    )
    with path.open("xb") as f:
        torch.save(
            dict(
                model=net.state_dict(),
                layout=(ROLES, FIELDS, SLOTS, SPANS),
                meta=meta,
                examples=sorted(seen),
            ),
            f,
        )
    (ROOT / "results" / ("train_" + TRANSFER + ".json")).write_text(
        json.dumps(dict(meta, sha256=digest(path)), indent=2) + "\n", encoding="utf8"
    )


if __name__ == "__main__":
    train()

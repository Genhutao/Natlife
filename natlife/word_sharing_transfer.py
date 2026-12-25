"""Post-train on interruptions, implicit subjects, alternatives and non-food actions."""

import json
from collections import Counter
from pathlib import Path
from random import Random

import torch
from torch.nn import functional as F

from .social_subject_say import examples
from .word_sharing import FORMAT, Sharing
from .word_sharing import NAME as PARENT
from .word_sharing_course import EMPTY, ITEMS, KNOWN, PREP, speaker
from .word_sharing_fit import REPORT as OLD_REPORT
from .word_sharing_fit import (
    ROOT,
    checks,
    controls,
    digest,
    evaluate,
    lessons,
    normalize,
    pack,
    signature,
    write_report,
)

NAME = "n1_word_sharing_context"


def actors():
    yield from speaker()
    for phrase in examples()["preference"]:
        yield phrase, PREP, "mention", "蛋挞", False


def more(r):
    def p(s):
        return r.choice(s.split("|"))

    def state():
        return r.choice(KNOWN + [EMPTY] * 5)

    def wrap(q):
        return (
            p(
                "|||||好呀|嘿嘿，|啊|啊，|嗯|哈|诶|啊喂|那|那好|好吧|来|小猫|小猫咪|喵，|猫猫|猫猫，|咦|呜|欸|等等，|这次|那就|小家伙，|可是|可是，|怎么，|唔，|那你|所以"
            )
            + q
            + p(
                "|||||哎|啊|啊？|啊！|呀|啊喵|嘛|呗|呢|哇|嘛|呢？|哦|嗷|好不好|嗯|嘛！|呀喵|谢谢|谢谢你|啦|喵|了|！|吧|？|。|...|猫猫|不行吗|哟"
            )
        )

    for _ in range(2):
        x = p(
            "我也要|我也想|我想|我想要|我也|我还想|我要|我还要|我也想要|我也得|让我也|我也去|我也可以|我也能|我也想试着|想要|我也想来|我也想去"
        )
        obj = p(
            "报名|参加比赛|参赛|应聘|打球|做饭|登台|上场|来|跑步|去玩|来玩|走了|踢球|陪你|加入|看书|画画|表演|学会|摸摸|说话|写作|做个游戏|建议|试试|听见|去打游戏|报名参加|游泳|改一下|学这个|运动|学猫叫|休息|看电影|抱抱你|叫两声|出去|离开|上学|给你摸摸|小猫|玩具|这个名字|这个游戏|你|参与|弄个玩具|上去|回去|喝水|吃药|吃饭了|吃亏|吃醋|开会|比赛|上台|唱歌|出门|陪伴|拿个球|参与一下|尝试一下|分工|尝试|睡觉|摸一下|安静一会|提醒你"
        )
        yield wrap(x + obj), state(), "other", "", False
        yield (
            wrap(
                p(
                    "来|这次|我|我先|你|他|那我|好|这就|好那我|换我|换你|没事我|还是我|你先|让我|行我|看我的"
                )
                + p(
                    "来吧|给你吧|去吧|先来|来啊|来啦|来试试|来一次|来嘛|再来|好了|换你来|来来来|来一下|来喽|来|来喵|来么|来一遍|来试下|上吧|来一个|也来|来呀|来玩|来做|来喽"
                )
            ),
            state(),
            "other",
            "",
            False,
        )
        yield (
            wrap(
                p(
                    "我来给你|我给你|那我给你|我想给你|分你一点|我也给你|我可以给你|让我给你|也帮你|我给|给你|我给你来个"
                )
                + p(
                    "顺毛|揉揉爪|摸摸头|摸摸耳朵|顺一下毛|挠挠|捋捋毛|梳梳毛|挠下巴|按按肩|摸摸毛|拥抱|抱抱|建议|按摩|摸一下|挠痒痒|揉一揉|洗洗脸|理毛|起个名字|撑伞|提个意见|摸摸|出个主意|建议吧|想办法|一个拥抱|点颜色看看|买个毛线球|读一下|拍拍背|看看|捏捏脸|梳理毛发|顺顺|挠挠下巴|顺顺背|挠一下|揉揉肚子|捏肩膀|顺毛毛|捋毛毛|揉耳朵|顺一顺毛|取名字|玩具|选个礼物|出个问题|抽张卡|递条毛巾"
                )
            ),
            state(),
            "other",
            "",
            False,
        )
        yield (
            wrap(
                p("你说|为什么|为啥|凭什么|怎么|你知道为什么|你觉得为啥|你猜|我想问问")
                + p(
                    "他|它|她|它们|我妈|阿姨|昨天他|他们|她们|我朋友|别人|我同学|那个小家伙|大家|这只狗|哥哥|小朋友|姐姐|同学|刚才那个人|那人|他爸|我哥|我弟|人家|同桌|那位"
                )
                + p(
                    "不给我吃东西|不让我吃|不分我一口|不分给我|不肯给我|不给我东西吃|不给我吃|不让我吃饭|不给你吃|不分她一点|不让我尝尝|不给我吃点|没给我吃|还不让我吃|不肯给我吃"
                )
            ),
            state(),
            "other",
            "",
            False,
        )
        yield (
            wrap(
                p(
                    "我也想吃|我想吃|我好想吃啊|想吃是想吃|我也想尝一口|我也喜欢吃|我还想吃|我也要吃|我喜欢吃|我想尝尝"
                )
                + p("，不过|但是|，但|，可|可惜|但其实|，但是我|但我现在|可是|却|但|不过我")
                + p(
                    "不能吃|不可以吃|你不用给我|我不能吃|我吃不了|吃不到|我过敏|怕过敏|过敏|不敢吃|我现在不能吃|算了|医生说不能吃|还是不吃了|我不能吃这个|我不应该吃|我吃不下了|不能吃这个|我不能要|肚子不舒服|你不要给我|不用分我|吃不了"
                )
            ),
            state(),
            "other",
            "",
            False,
        )
        yield (
            wrap(
                p(
                    "给我|你能给我|能不能给我|能分我|可以分我|能不能分给我|分给我|想给我|能否给我|你分我|也给我|能给我|分我|我要|我也要|我也想|可以让我|可不可以给我|能不能让我"
                )
                + p(
                    "一丢丢|一点点|一丁点儿|一点儿|一小口|一点|一大口|一点点儿|半口|一丁点|一点也行|一小块|一块|一小份|一小点|一点点的|一片|两口|一丢丢的|一小点儿"
                )
                + p(
                    "吃|吃呢|吃不|尝|尝尝看|尝下|尝一尝|吃嘛|吃好不好|吃吗|尝尝吗|吃行不|吃可以不|试吃|吃行吗|吃好吗|尝个鲜|吃吃"
                )
            ),
            state(),
            "ask",
            "",
            False,
        )
        yield (
            wrap(
                p("我也|我|我也想|小猫我也想|我也要|我也想要|我也可以|可以给我|我想|我也要来|我也得")
                + p(
                    "啃一口|咬一口|吃吃看|吃一个|沾点光尝尝|尝一下|来上一口|来一口|再吃一口|来上一点|也吃一口|分到一口|吃一小口|也吃|吃一块|试吃一下|分一口|尝一小口|尝两口|尝点儿|咬一小口"
                )
            ),
            state(),
            "ask",
            "",
            False,
        )
        yield (
            wrap(
                p(
                    "我不是说|我没让你|你真的|你觉得|听说|我说的不是|我在说|她也说|请学我说|请你复述|不是我说|我要说的是|我问他|她说|你怎么知道我|我并没有说|我只是说"
                )
                + p(
                    "我想吃|给你吃|我也想吃|我给你吃|我也要吃|我也要|我还没拿到|你为什么不给我吃|给我吃|他吃什么|分给我|拿到了|我收到啦|喂你吃"
                )
            ),
            state(),
            "other",
            "",
            False,
        )
    for k, bank in (
        (
            "history",
            "我是真的已经拿到了吗|我真的收到了吗|我刚刚拿到没|我究竟吃到了吗|我刚是不是吃到了|我刚刚拿到了吗|我刚有说拿到了么|我现在拿到了没|你有给我吗|你刚才到底给我吃了没|你真的分给我了吗|你真给我了么|刚才谁收到吃的|刚刚是谁收到了|刚才谁拿到了吃的|你真的给了么|刚才是谁递给谁|你给我的还是我给你的|我刚刚真接到了么|我说过收到了么|我刚刚拿到了没有|刚刚是谁把吃的分给我|你把吃的给谁了|你给了谁一份|我真收到啦？",
        ),
        (
            "lack",
            "我没有拿到|没拿着|我都没有接到|你没给我啊|其实我没接住|还没送到|我都没拿到|一口没吃着|人家没接到|我都没收到|我没拿到呀|没有接住|我没有拿着|我也没吃到|可我没有收到|我没拿着|没有到我手上|我手上啥都没有|我真的没拿到|我还没拿着|没拿到手里",
        ),
        (
            "name",
            "你刚才提到的零食叫啥|刚刚说的那种吃的叫什么|给我的是哪种食物|刚才给我的是啥吃的|你刚刚分给我啥了|你递给我的是什么呀|你刚刚说的那款零食是啥|你提的那份食物叫什么|你给我分的什么吃的|你刚才给我的叫啥|你分了什么给我|刚才说的那东西是什么吃的|你说的吃的叫啥|刚才我们吃的那个叫什么|你刚分了啥给我|刚才你说啥来着，吃的那个",
        ),
        (
            "receive",
            "收到啦谢谢|接住啦|接到了哦谢谢|接到了谢谢你|哇我接住了|刚刚拿到了|我接到了谢谢|接过来吃|我吃到啦|我拿到了哦|拿到了谢谢你|我已经接住啦|我接过来咬一口|我拿到喽|我接过来|（接过来尝了一口）|我收到咯|我刚刚吃到了|我接住了谢谢|拿到啦|我收到了谢谢|刚拿到|（伸手接过）",
        ),
        (
            "give",
            "给你尝一小口|给你也留点|给你也尝一口|你尝点|我喂你一口|我也分给你一点|嘿，来，给你吃|我给你留了一个|我喂你吃好不好|换我来喂你|换我喂喂你|我递给你吃|让我来喂你吧|我给你也留一点吃|我会把我的分给你|换我分给你|我给小猫吃|我给你吃吃看",
        ),
        (
            "decline",
            "留给你自己吃|我还是不吃啦|还是你自己吃吧|别，留给你吃|我不饿先不要|你留着自己吃|留给你自己吃啦|留给你自己吧|不必给我了|算了算了还是不吃了|算啦我不吃了|我不要你给我吃了|嗯我不吃了|我想了想还是不吃|不用啦我不饿|不用了谢谢|你留着自己吃吧|你留着吧|不想吃了拿回去吧|我才不吃呢|不用了，我不饿",
        ),
        (
            "protest",
            "怎么能自己吃独食|刚才说要分给我一口呢|说好的给我一口呢|说好也要给我的那份呢|说好的分我点呢|说好给我吃的呢|你不是说好了要分我吃吗|说好要分我点的呢|说好的那一口呢|说好的分我一块呢|我的呢，不是说好了吗|说好的也给我尝一口呢|咋就不给我尝尝呢|为什么没我的呀|凭啥你吃独食|你自己都吃了|怎么不给我也来一口|怎么不给人家吃|怎么会没我的份",
        ),
    ):
        yield wrap(p(bank)), r.choice(KNOWN), k, "", False
    for _ in range(4):
        x = p(
            "泡芙|桃子|雪梨|红糖|香辣|松露|柠檬|蜂蜜|核桃|花生|咸蛋黄|椰子|枇杷|香草|鲍鱼|牛奶|海苔|小熊|黑椒|酥皮|冰糖|果仁|橄榄|玉米|芝士|火腿|冰皮|椒盐|海盐|无糖|猪肉|鲜鱼|香草|小米|红豆|抹茶|芝麻|巧克力"
        ) + p(
            "球|冻|饼|酥|汤|脆|薄脆|曲奇|干|糕|枣|虾片|冰棒|冰沙|牛乳|卷|冰淇淋|糖|香饼|千层|蛋糕|可可|脆片|月饼|贝果|甜点|脆饼|薯条|乳酪|吐司|小丸子|雪糕|小饼干|派|果脯"
        )
        if r.random() < 0.25:
            x = r.choice(ITEMS)
        a = p(
            "我最喜欢吃|我特别爱吃|爱吃|给我选我会挑|要是我，我会选|我想要|我就挑|我喜欢|我挺喜欢吃|要说吃的，我喜欢|当然是|我爱吃|我想尝一口|我最喜欢|我偏爱|我想来点"
        )
        b = p(
            "。|！|，口味有点怪。|，我从小就爱。|，你也想吃吗？|，真的很好吃。|，又脆又香。|，我猜你肯定也喜欢|，我喜欢那个味道。|，甜甜香香的。|，一口一个。|，有点苦。|，咸中带甜。|，软乎乎的。|，酥酥脆脆。|，软糯香甜。|，甜中带酸。|，脆得很。|，香甜可口。|，软软的那种！"
        )
        yield a + x + b, PREP, "mention", x, False
        yield (
            wrap(
                p(
                    "给我留点|我也想吃|我也要吃|我要吃|能分我点|能给我点|我要尝点|想吃|我也尝尝|分我一点|我想试试|我想吃|给我分点"
                )
                + x
            ),
            state(),
            "ask",
            x,
            False,
        )
        yield (
            wrap(
                p(
                    "给你吃|我给你一份|我喂你吃|来，给你吃|来，分你一点|分给你点|我给你一块|我给你吃|我给你一点|我分给你一些"
                )
                + x
            ),
            state(),
            "give",
            x,
            False,
        )


def run(seed=469234, draws=1996, steps=1880):
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.manual_seed(seed)
    path = ROOT / "adapters" / (NAME + ".pt")
    report = ROOT / "results" / ("train_" + NAME + ".json")
    if path.exists() or report.exists():
        raise FileExistsError(NAME)
    old = json.loads(OLD_REPORT.read_text(encoding="utf8"))
    train, val, _ = lessons(old["seed"], old["draws"])
    if (
        signature(train) != old["inputs"]
        or digest(ROOT / "adapters" / (PARENT + ".pt")) != old["sha256"]
    ):
        raise ValueError("changed source")
    if any(digest(ROOT / k) != v for k, v in old["sources"].items()):
        raise ValueError("source drift")
    r = Random(seed)
    skip = {normalize(t) for t, *_ in [*controls(), *checks(), *val]}
    seen = {normalize(t) for t, *_ in train}
    new = {}
    for i in range(draws):
        for row in more(r):
            t = normalize(row[0])
            if t not in skip and t not in seen:
                new[t, row[1]] = row
    hold = set(r.sample(sorted({t for t, c in new}), 2000))
    new_val = [v for (t, c), v in new.items() if t in hold]
    added = [v for (t, c), v in new.items() if t not in hold] + list(actors()) * 20
    rows = train + added
    net = Sharing.load(PARENT).reader
    print(len(rows), len(added), len(new_val), Counter(x[2] for x in added), flush=True)
    x, o, c, y = pack(rows)
    opt = torch.optim.AdamW(net.parameters(), lr=0.00064, weight_decay=0.004)
    anneal = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=0.000042)
    trace = []
    for step in range(1, steps + 1):
        b = torch.cat([torch.randint(len(train), (80,)), torch.randint(len(train), len(rows), (76,))])
        w = int(x[b].ne(0).sum(1).max())
        net.train()
        z = net(x[b, :w], o[b, :w], c[b])
        loss = 0
        for logits, t, weight in zip(
            z, y[b].T, (1, 0.4, 0.65, 0.38, 0.61, 0.35, 0.32, 0.32), strict=True
        ):
            valid = t.ne(-100)
            if valid.any():
                loss = loss + weight * F.cross_entropy(logits[valid], t[valid])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 0.95, error_if_nonfinite=True)
        opt.step()
        anneal.step()
        if step % 400 == 0 or step in (1, steps):
            trace.append((step, round(float(loss.detach()), 5)))
            print(trace[-1], flush=True)
    saved = torch.load(ROOT / "adapters" / (PARENT + ".pt"), weights_only=True, map_location="cpu")
    assert saved["format"] == FORMAT
    saved["reader"] = net.state_dict()
    seen = {normalize(t) for t, *_ in rows}
    fresh = [x for x in checks() if normalize(x[0]) not in seen]
    for group in (fresh, list(controls()), val, new_val):
        assert not seen.intersection(normalize(x[0]) for x in group)
    results = {
        k: evaluate(net, group, 100 if k == "replay" else 15)
        for k, group in (
            ("generated", val),
            ("additional", new_val),
            ("replay", fresh),
            ("controls", list(controls())),
            ("narrator", list(actors())),
        )
    }
    print([(k, d["passed"], d["count"]) for k, d in results.items()], flush=True)
    with path.open("xb") as f:
        torch.save(saved, f)
    sources = {
        **old["sources"],
        **{
            k: digest(ROOT / k)
            for k in ("word_sharing_fit.py", "social_subject_say.py", Path(__file__).name)
        },
    }
    write_report(
        report,
        dict(
            seed=seed,
            steps=steps,
            draws=draws,
            parent=old["sha256"],
            sha256=digest(path),
            sources=sources,
            additional=len(added),
            training=len(rows),
            text_count=len(seen),
            inputs=signature(added),
            history=trace,
            results=results,
            scope="Transfer from the previous shared-activity reader. Replay prompts influenced new lesson families. Synthetic validation is within families. Narrator rows are training examples. Voice unchanged.",
        ),
    )


if __name__ == "__main__":
    run()

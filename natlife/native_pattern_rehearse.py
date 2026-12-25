"""Training-only rehearsal of the same memory under small edits in its context.

Provenance stays with slots throughout, without any span matching at runtime.
The target lives in the fast MLP's value coordinates including the EOS vector.
"""

import torch
from torch.nn import functional as F

from .native_pattern_data import build
from .native_plastic import CHANNELS
from .native_trace import CAP, STEPS
from .native_trace_fit import fingerprint

BORDERS = (
    (
        "P说A过后心里@|P试了%A，感觉@|P试过%A之后@|A让P@|P表示做完A就@|P通过A总算@|A过后P@|P尝试A之后说@|P靠A终于@|P靠A才@|对P来说，A能让自己@|P刚结束A就@|P试着A，终于@|P去A后觉得@|P开始A之后@|P做了%A然后@",
        "没那么烦了|松了一口气|轻快了|好受许多|压力小了很多|如释重负|没那么压抑了|摆脱了焦躁|放松下来|心情舒畅|舒缓了很多|解除了紧张|不再惴惴不安|不再发愁|紧张缓解了|舒展了|平静了许多|心头一松|有了片刻的安宁",
        "P试过A却仍然@|A没用，P还是@|A后P照旧@|P试了%A仍@|P本以为A有效，实际上@|P一A就@|P又去A，依然@",
        "很紧绷|更焦躁|心烦意乱|压力很大|很不舒服|烦躁不安|情绪很差|心慌得很|焦急万分|闷闷不乐|难以放松|特别烦恼|放松不了",
    ),
    (
        "P吃了%A后说@|P尝了%A就说@|P试吃A觉得@|P刚吃完A就说@|A的味道让P觉得@|A的口感P认为@|P觉得A尝起来@|A在P看来@|P品尝A之后直夸@|A这道菜P说@",
        "非常可口|很合胃口|还挺不错|令人满意|香得很|味道好极了|味道太棒了|十分美味|味道刚好|好吃得很",
        "P说A@|P吃了%A，觉得@|P尝过A后说@|A被P评价为@|A对P来说@",
        "难吃|味道一般|太腻了|难以下咽|咽不下去|没有什么味道|味道怪怪的|不怎么好吃|实在太辣|有点吃不惯",
    ),
    (
        "P连续A了好一阵也@|P在忙A时@|P试了%A后说@|A对P来说@|P觉得A干起来@|P说自己A也@|P说A干一天都@|P连着几天A都@|P在Y负责A，感觉@|P干A的活，直说@",
        "毫不费力|不感到累|没怎么出汗|不吃力|不怎么费劲|没觉得累|不觉得费劲|不觉疲惫|几乎不消耗体力|不感觉辛苦",
        "P在Y做A时@|P试了%A之后@|P认为A@|P干了一天A，@|P没想到A让自己@",
        "累到想睡觉|相当疲惫|累得不轻|很吃力|并不轻松|使不上劲|特别辛苦|消耗很大|特别累|精疲力竭",
    ),
    (
        "P到了A，在那里@了X|P在A那儿@了X|P在A的里侧@了X|到了A，P说自己@了X|P在A边上@了X|P从A这边@了X|P说从A顺利@了X|P和Z在A@了P的X",
        "找出|找回|找到|取回|寻到|发现|翻出|找着",
        "P走遍A仍@X|在A，P@X|P到了A却@X|P翻过A，@X",
        "没拿到|没找着|找不回|没发现|找不到|没找到",
    ),
    (
        "A%听完了我的@|A%听我把@说到结尾|A%听我讲完了@|我开口讲@，A%听到了最后|我讲@的时候，A%一直听到我说完|我说完@后A才说话|A等我叙述完@才开口|我把@讲完之前A都在听|A%听完我关于Z的@|A%听我把@从头讲到尾|我终于说完了@，A一直听着",
        "发言|困惑|经历|讲述|抱怨|解释|故事|烦恼|心里话|遭遇|回忆|演讲|陈述|叙述|想法|意见|理由|看法|委屈",
        "A%听完Z的@|A%听着Z把@说完|我%听完A的@|A没听完我的@就走了|A说不想听我的@|A在我说@时打断我|我说@没说完，A就走了|A叫我别说@了|A在听Z讲@，没听我说|我听A讲完@才回应",
        "发言|心声|抱怨|故事|解释|烦恼|看法|陈述|讲述|理由|心事|经历|意见|演讲",
    ),
)


def variations(r, k):
    pick = lambda t: r.choice(t.split("|"))
    pos, ex, neg, fail = BORDERS[k]
    adv = (
        pick(
            "耐心地|一直|静静地|很仔细地|安静地|专心地|默默地|认认真真地|从容地|认真地|全神贯注地|静静|坐下后|很有耐心地|平静地|默不作声地"
        )
        if k == 4
        else pick(
            "下|一下|一回|一会儿|一会|几次|一阵|一阵子|一次|两次|几天|半天|一整天|好几天|两回|几回"
        )
    )

    def phrase(stem, terms):
        return pick(stem).replace("@", pick(terms)).replace("%", adv) + pick("。|。|。|！|")

    return phrase(pos, ex), phrase(neg, fail)


def packet(r, k, data):
    from .native_pattern_contrast import DESTINATIONS
    from .native_pattern_learn import fill, identity, lesson

    slots = fill(r, k)
    slots.update(Z=identity(r), Y=r.choice(DESTINATIONS))
    while slots["Z"] in (slots["A"], slots["P"], "我", "她", "他"):
        slots["Z"] = identity(r)
    a, no = variations(r, k)
    b, _ = variations(r, k)
    if r.random() < 0.45:
        second = lesson(r, data, k, "event", dict(slots, D=str(int(slots["D"]) % 28 + 1)))
    else:
        second = build("event", k, "M月D日，" + b, dict(slots, D=str(int(slots["D"]) % 28 + 1)))
    return (
        build("event", k, "M月D日，" + a, slots),
        second,
        build("skip", k, "M月D日，" + no, slots),
        build("event", k, "M月D日，" + a, dict(slots, A=slots["B"])),
    )


def draw_rehearsal(r, data, protected, width):
    from .native_pattern_contrast import paired_draw

    n = width // 8
    if not n or width - 4 * n < 8:
        raise ValueError("rehearsal needs room for at least 8 replay rows")
    rows, groups = paired_draw(r, data, protected, width - 4 * n)
    for _ in range(128 * n):
        if len(rows) == width:
            return rows, groups
        k = r.choice((0, 0, 1, 2, 3, 4, 4))
        mix = packet(r, k, data)
        if all(len(x.text) < CAP and fingerprint(x.text) not in protected for x in mix):
            rows.extend(mix)
    raise RuntimeError("no valid rehearsal batch")


def rehearsal(net, item, out, rows):
    # Supervision passes the true start and end to an isolated, detached
    # teacher. The differentiable side sees predicted positions only.
    n = len(rows) // 8
    index = torch.arange(len(rows) - 4 * n, len(rows)).reshape(n, 4)[:, [0, 1, 3]].flatten()
    picked = item.select(index)
    logits = out.spans[index]
    truth = torch.tensor([rows[i].spans for i in index.tolist()]).view(*logits.shape[:-1], 1)
    steps = torch.arange(STEPS).expand(len(index), -1)
    with torch.no_grad():
        sharp = torch.full_like(logits, -28).scatter_(-1, truth, 28.0)
        gold = net.values(picked, sharp, steps)[:, 0, :, :CHANNELS]
    pred = net.values(picked, logits, steps)[:, 0, :, :CHANNELS]
    # A changed final token matters even if all previous tokens agree.
    err = (pred - gold).square().sum(-1)
    worst = err.amax(-1).mean()
    same = pred.reshape(n, 3, STEPS, CHANNELS)
    anchor, reword, alternative = same.unbind(1)
    near = (anchor - reword).square().sum(-1).amax(-1)
    far = (anchor - alternative).square().sum(-1).amax(-1)
    return worst + 0.2 * (near + F.relu(0.50 - far)).mean()

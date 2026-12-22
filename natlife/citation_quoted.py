"""Contrastive training for requests to justify a previous factual answer.

In exchanged pairs the quoted span is invariant, the intent changes. In the
other pairs the intent survives completely different quoted spans. The
relation decoder is frozen and cannot learn any factual answer here.
"""

import json
import random
from pathlib import Path

import torch
from torch.nn import functional as F

from .citation import Citation, evaluate, pick, synthetic
from .concept_train import ROOT
from .continual import digest
from .studio import OBJECTS, SCENES, SPEAKERS
from .studio_collect import HOME
from .timeline import batch_text


def quartet(r):
    p = lambda s: pick(r, s)
    place = r.choice(SCENES)
    item = r.choice(OBJECTS)
    name = r.choice(SPEAKERS)

    def fill(s):
        return s.replace("X", item).replace("P", place).replace("N", name)

    def quote():
        a, b = r.choice((("「", "」"), ("“", "”"), ("『", "』"), ("‘", "’"), ("", "")))
        return (
            p(
                "你曾经表示|你的答复是|我看你回答|你前面讲|听你刚才讲|你刚提起|你刚才讲了|刚才听你说|你回复道|你前面答过|你写着|你讲过|听你说|你说的是|前面的答案是|上条答复是|你原话是|刚才那句是|你说|刚才你讲|他说|你刚回答|你刚才提到"
            )
            + a
            + fill(
                p(
                    "X应该是在P|原先说的是P吧|看上去就在P里|和N有关|为什么这么说|我根据你给的线索推断的|这件事大概还要再确认|N在P放了X|没有直接证据|我会到P去看一看|当时应该会去P|我觉得在P|我建议到P|试着去P看看吧|可能放在P|P那边|X不是在P么|我从两句话里找到的|我没想清楚|根据你刚才的说法我会去P找X|要找的话我觉得得去P|别担心|不用给理由|这只是推断|不清楚你的意思"
                )
            )
            + b
            + p("，|。|！|；|。好，|然后呢，|。我问你，|。我想知道，|。可是，")
        )

    why = r.choice(
        (
            p("你怎么|为什么能|你凭啥能|你怎么会|为什么你会|你是怎样|你又如何能|你咋能|你如何|你是怎么")
            + p(
                "从头几句话里|根据我给的说法|从那些信息|从刚才那点提示中|按我的描述|从上面的内容|听了这些就|从这堆话里|根据前边的事|看完就|由我的叙述|听了我讲的这些|从我那句话里|照我的话|由刚刚那两个提示|从之前几轮|从最初那几句"
            )
            + p(
                "认定是P|判断是P的|想到P的|推断出P呢|推到那里的|推出应该是P|知道要找N的|推理到P|把X跟P联系上的|确定是N|知道去哪里了|得出刚刚那个答案|认出X的去向|知道X的所在地的|判断去哪里|认定结果的|断定就在那儿|得出这种结论"
            ),
            p(
                "你能不能|方便的话|你可不可以|请|试着|能不能帮我|能否|麻烦你|帮忙|请你|你要不要|你得|我想听你|"
            )
            + p(
                "给我讲讲|解释|告诉我|帮忙指出|列举一下|复盘一下|按先后讲|还原一下|给个说明，关于|展开说说|详细列下|写出|说一下|让我知道"
            )
            + p(
                "你用到的两个提示|判断时用了哪几条信息|决定这件事的那几句话|结论所依据的说法|推测背后的每条证据|连接这几条信息的步骤|前因后果|你是从哪几句判断出来的|从线索到答案的过程|中间经过了哪几个地方|得出这个答复用的所有依据|是哪几个条件让你得出这个结果|中间的因果和关联|形成这份判断的根据|我给过的相关提示|支持P这个结论的话|你的理由是哪些|原来那个地点的由来|你的参考内容|你根据的是哪几句话|你靠的什么线索"
            ),
            p("把|把刚才|那就把|能把|请把|你能把|请你将|可不可以把|帮我把|帮我将")
            + p(
                "中间的关系|来龙去脉|推到那里的几步|最开始到最后的关联|这几条线索|你的推断过程|一步一步的根据|这两层关系|你依据的那几条|判断依据|你推理时依据的信息|你参考的几条话|从X到P每一环|我给的相关证据|所有信息之间的联系"
            )
            + p(
                "说一遍|讲解一下|详细说一下|串起来说|告诉我|简短列出|一条条写出|展开讲出来|讲明白些|各说一下|连在一起说|按顺序复述下|重新讲清楚吗|说说看"
            ),
        )
    ) + p(
        "|？有几句就讲几句|，按顺序讲一下|？讲一下每一步行不行|，讲明白|？能分成两段讲吗|，可以列一下吗|，给我讲一下中间都有什么联系|？每一层都想听听|？请把前后两句连起来说明|，可以把依据列全吗|？非常好奇|||||"
    )
    no = p(
        "现在X在哪里|那边究竟放了什么|不是，我没让你解释|不要把上面的话都说出来|再仔细看看，X其实在P|你是不是忘了我说的事|我只想知道X在哪儿|咱们去那里要坐什么车|我能相信他吗|这词用英文怎么说|谁把消息传给N了|你觉得我现在是什么心情|我之前拿的X在谁手里|我也觉得P比较靠谱|P好玩吗|别猜了，不用再分析|这句话换个说法|你现在想吃什么|到P有几步路|接着跟我讲故事|你是不是又没听懂我的意思|你为什么不喜欢我|你觉得现在该如何选择|能不能告诉我在哪个地方|解释一下什么叫推理|为什么N今天没吃饭|你怎么做一碗面|到底是先放的X还是先放的书|没让你接着说|现在请换个话题|请把那句话原样重复下|你知道些什么|你刚说的东西在不在P|怎么到P去|先别动，等我讲完|谁教谁|这次我想看你做一遍|告诉我你怎样想象这个世界|N准备怎么做|我以为你会说别的|先说说我原本的愿望|现在还有没有人肯帮我|那就去P吧|你可以先问我再作判断吗|你觉得我应该怎么做|你以为我还是小孩子么"
    )
    a, b = quote(), quote()
    end = p("？|嘛|。||呢|呀|，可以么")
    return [(prefix + fill(s) + end, int(y)) for prefix in (a, b) for y, s in enumerate((no, why))]


def train():
    seed = 712275
    steps = 1800
    name = "n1_citation_quoted"
    parent = "n1_citation"
    path = ROOT / "adapters" / (name + ".pt")
    report = ROOT / "results" / ("train_" + name + ".json")
    if path.exists() or report.exists():
        raise FileExistsError(path)
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    rng = random.Random(seed)
    net = Citation.load(parent)
    snapshot = HOME / (parent + ".pairs.json")
    data = json.loads(snapshot.read_text(encoding="utf8"))
    progress = []
    before = evaluate(net, data["holdout"])
    blocks = (net.tok, net.local, net.read)
    params = [v for block in blocks for v in block.parameters()]
    opt = torch.optim.AdamW(params, lr=0.00043, weight_decay=0.002)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=0.00005)
    for i in range(1, steps + 1):
        rows = [it for _ in range(5) for it in quartet(rng)]
        rows.extend(
            rng.choice(data["train"]) if rng.random() < 0.45 else synthetic(rng) for _ in range(20)
        )
        texts, target = zip(*rows)
        s = net.cue(batch_text(texts)[0])
        pred = s[:20].reshape(5, 2, 2)
        label = torch.tensor(target, dtype=torch.float)
        match = F.binary_cross_entropy_with_logits(s, label)
        difference = F.relu(5.5 - pred[:, :, 1] + pred[:, :, 0]).mean()
        stable = (pred[:, 1].sigmoid() - pred[:, 0].sigmoid()).square().mean()
        loss = match + 0.06 * difference + 0.3 * stable
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
        opt.step()
        sched.step()
        if i % 300 == 0:
            progress.append(dict(step=i, last_loss=float(loss.detach())))
            print(progress[-1], flush=True)
    torch.save(dict(alphabet=net.alphabet, model=net.state_dict()), path)
    stats = dict(
        seed=seed,
        steps=steps,
        rows=steps * 40,
        contrasts=steps * 5,
        trainable=sum(p.numel() for p in params),
        source=digest(Path(__file__)),
        snapshot=digest(snapshot),
        parent=digest(ROOT / "adapters" / (parent + ".pt")),
        sha256=digest(path),
        before=before,
        after=evaluate(net, data["holdout"]),
        progress=progress,
    )
    print(stats["before"], stats["after"], flush=True)
    report.write_text(json.dumps(stats, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    train()

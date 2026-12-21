"""Compositional supervision for public social acts. Used only at training time."""

import json
import time
from pathlib import Path

import torch
from torch.nn import functional as F

from .affective_memory import ACTS, FEELINGS, N
from .affective_voice import VARIANTS, AffectiveVoice
from .concept_train import ROOT
from .continual import digest

MOOD = ("", "难过", "委屈", "生气", "紧张", "担忧", "害怕", "孤独", "开心", "松了口气", "疲惫", "平静")
ACK = (
    (),
    (
        "听着挺难受的。你愿意从最让你难过的那一刻讲起吗？",
        "难过的时候也不必急着振作。你想说多久都行。",
        "听到你说难过，我想先陪你待一会儿。",
    ),
    (
        "这种委屈憋在心里太难受了。哪句话最戳你？",
        "我听见你的委屈了。你希望人家听明白的是什么？",
        "你可以在这儿把委屈说出来，不用急着替别人解释。",
    ),
    (
        "你还在气头上。有什么话想先在这儿说说？",
        "我听出来你很生气。你最不能接受的是哪一点？",
        "生气也是一种反应。我想听听刚才发生了什么。",
    ),
    (
        "有点紧张啊。你此刻最悬着的是什么？",
        "紧张起来的时候，说话慢一点也没关系。",
        "你说的是紧张。你想让我陪你缓一会儿吗？",
    ),
    (
        "听见你的担忧了。心里最放不下的是哪部分？",
        "心里一直悬着，也怪累的。你想从哪儿说起？",
        "这件事让你挂心了。脑子里反复出现的是哪个念头？",
    ),
    (
        "我听到你说害怕了。你想说说让你怕的是什么吗？",
        "害怕的时候，不用逼自己马上讲清楚。我听着。",
        "慢慢来，愿意说多少就说多少。我在。",
    ),
    (
        "一个人撑着挺孤单的。现在想聊点什么？",
        "有时候想要的就只是有个人接一句话。我在听。",
        "你说感觉孤独。要不从今天发生的一件小事聊起？",
    ),
    (
        "听上去你好开心！我也想听听最精彩的那一刻。",
        "这份开心值得多停留一会儿。跟我说说吧。",
        "真替你高兴！发生什么好事啦？",
    ),
    (
        "总算能松口气啦。现在舒服一点了吧？",
        "听到你缓过来了，我也替你宽心。",
        "嗯，心里那根弦终于能松一松了。",
    ),
    (
        "听着就累。要不先歇会儿，等你想说了再说？",
        "你已经很疲惫了。在我这儿不用硬撑。",
        "感觉累了，就先把话放在这儿也行。",
    ),
    (
        "现在心里挺平静的呀。要接着聊刚才的事吗？",
        "嗯，平静一点也挺好。",
        "你说现在心里很平静，我听明白了。",
    ),
)
HELP = (
    (
        "先列出你能改变的那一件事。你现在最卡在哪儿？",
        "先说说眼前最棘手的部分，我们找一个能马上试的小办法。",
        "你最想先解决哪件事？说清楚它，我们一起定第一步。",
    ),
    (
        "今天先把最费心的安排挪一挪，给自己留点缓冲。",
        "可以找个信得过的人，直接说你今天想有人陪。",
        "先给难过留一点时间，再只挑一件容易的小事做。",
    ),
    (
        "先把经过和你希望对方明白的事分开写下来，再选一句最想说的话。",
        "可以试着说：刚才那句话让我很委屈，我想把我的版本说完。",
        "先找一个愿意听你讲完的人，把当时的事顺一遍。",
    ),
    (
        "先把想回的话写在草稿里，等气消一点再决定要不要发。",
        "试试先离开争执一会儿，再把最介意的那件事说清楚。",
        "先把希望对方改变的那一件事写下来，再考虑怎么开口。",
    ),
    (
        "把最紧张的那一步拆小，先在没压力的地方试一遍。",
        "只想下一分钟要做的动作，先练一遍开头。",
        "找个熟悉的人陪你预演一次，试到心里有点数就好。",
    ),
    (
        "把已经确定的事和担心会发生的事分两列，先核实其中一项。",
        "给自己定个下一次查看进展的时间，中间先做一件可控的事。",
        "先列出担心的结果，再为其中最可能的一个准备备选方案。",
    ),
    (
        "先找个让你觉得踏实的地方，再联系一个信得过的人陪你。",
        "试着告诉身边可靠的人，你害怕什么、希望他怎么陪你。",
        "先把最让你害怕的那一点说清楚，找人陪你一起面对。",
    ),
    (
        "可以给熟悉的人发一句：今天有空陪我聊十分钟吗？",
        "要不约一个聊得来的人，一起吃顿简单的饭？",
        "从一条短消息开始吧，发给那个你最想说话的人。",
    ),
    (
        "趁还记得，写下这次最开心的一个瞬间。",
        "要不要把这件好事分享给你最想告诉的人？",
        "今天给自己安排个小小的庆祝吧。",
    ),
    (
        "趁现在安稳下来，记下这回最帮得上忙的那个办法。",
        "先歇一小会儿，再决定剩下的事情哪些可以晚点做。",
        "把这次帮你缓过来的事记下来，留给下次参考。",
    ),
    (
        "先停一下，划掉一件可以推迟的事，给自己留十分钟休息。",
        "先把今天真正非做不可的一件事挑出来，其他的留到休息后再看。",
        "先让自己坐下来缓一会儿，再想想哪件事可以请人帮忙。",
    ),
    (
        "趁思路清楚，把几种选择写下来，先试最容易撤回的一种。",
        "先把你想要的结果用一句话写清楚，再定第一步。",
        "先整理一下手头的信息，把需要确认的地方圈出来。",
    ),
)


def targets():
    for k in range(VARIANTS):

        def item(kind, a, b, text):
            return [ACTS.index(kind), a, b, k], text

        yield item(
            "silence", 0, 0, ("好，先不打扰你。", "嗯，你想聊时再叫我。", "好，给你留点安静的时间。")[k]
        )
        yield item(
            "listen",
            0,
            0,
            ("好，我听着。你慢慢说。", "我先不出主意，等你说完。", "好，想从哪儿讲都可以。")[k],
        )
        yield item(
            "clarify",
            0,
            0,
            (
                "我还拿不准，怕把你的意思说错了。你愿意告诉我吗？",
                "我没有足够的线索判断现在的感受。",
                "这点我还不确定。你愿意再说一点吗？",
            )[k],
        )
        for a in range(N):
            yield item("advice", a, 0, HELP[a][k])
            if not a:
                continue
            u = MOOD[a]
            yield item(
                "listen",
                a,
                0,
                (
                    f"你提到{u}。我先听，接着说吧。",
                    f"我听见了，你说的是{u}。你慢慢讲。",
                    f"嗯，{u}。你说，我先不插话。",
                )[k],
            )
            yield item("empathize", a, 0, ACK[a][k])
            yield item(
                "acknowledge_other",
                0,
                a,
                (
                    f"你说对方{u}。听到这件事，你自己是什么感受？",
                    f"我听到你说那个人{u}。你想聊聊对方的情况吗？",
                    f"对方{u}。你是想陪那个人聊聊，还是也有自己的感受想说？",
                )[k],
            )
            yield item(
                "ask_self",
                a,
                0,
                (f"你刚才说的是{u}。", f"按你最近那次描述，你{u}。", f"我记得你提到{u}。")[k],
            )
            yield item(
                "ask_other",
                0,
                a,
                (f"你说对方{u}。", f"我记得你提到那个人{u}。", f"按你的说法，对方{u}。")[k],
            )
            yield item(
                "clarify",
                a,
                0,
                (
                    f"你提到自己{u}，对方的感受还不清楚。",
                    f"目前我只知道你{u}。对方呢？",
                    f"你说你{u}，我还不知道对方怎么想。",
                )[k],
            )
            yield item(
                "clarify",
                0,
                a,
                (
                    f"我知道的是对方{u}，你的感受还不清楚。",
                    f"你说过对方{u}。那你自己呢？",
                    f"对方{u}。我还不确定你自己的感受。",
                )[k],
            )
            for b in range(1, N):
                v = MOOD[b]
                if a == b:
                    s = (
                        f"你们俩都提到了{u}，但具体感受未必完全相同。",
                        f"说法很接近。你和对方都提到{u}。",
                        f"你说你{u}，对方也是。",
                    )[k]
                else:
                    s = (
                        f"你说你{u}，对方{v}。",
                        f"你提到的是{u}，对方的感受是{v}。",
                        f"不太一样。你{u}，而对方{v}。",
                    )[k]
                yield item("compare", a, b, s)


def train(steps=3500):
    torch.set_num_threads(1)
    torch.manual_seed(751311)
    frames, strings = zip(*targets(), strict=True)
    letters = tuple(sorted(set("".join(strings))))
    mapping = {c: i + 2 for i, c in enumerate(letters)}
    width = max(map(len, strings)) + 1
    x = torch.tensor(frames)
    y = torch.zeros(len(strings), width, dtype=torch.long)
    for i, t in enumerate(strings):
        y[i, : len(t) + 1] = torch.tensor([mapping[c] for c in t] + [1])
    model = AffectiveVoice(letters, width)
    opt = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=0.007)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=0.00032)
    seen = y > 0
    start = time.monotonic()
    for i in range(1, steps + 1):
        ids = torch.randint(len(frames), (36,))
        out = model(x[ids])
        error = F.cross_entropy(out.transpose(1, 2), y[ids], ignore_index=0)
        opt.zero_grad(set_to_none=True)
        error.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.1, error_if_nonfinite=True)
        opt.step()
        schedule.step()
        if i == 1 or i % 250 == 0 or i == steps:
            with torch.no_grad():
                result = torch.cat([model(chunk) for chunk in x.split(64)])
                hit = ((result.argmax(-1) == y) | ~seen).all(1).sum().item()
                prob = result.softmax(-1)[seen].max(-1).values.min().item()
                print(
                    i,
                    round(error.item(), 4),
                    hit,
                    len(frames),
                    round(prob, 4),
                    round(time.monotonic() - start, 1),
                    flush=True,
                )
                if hit == len(frames) and prob > 0.92:
                    break
    if hit != len(frames) or prob < 0.65:
        raise RuntimeError("incomplete fit")
    path = ROOT / "adapters" / "n1_affective_voice.pt"
    torch.save(
        dict(model=model.state_dict(), width=width, alphabet=letters, labels=(ACTS, FEELINGS, VARIANTS)),
        path,
    )
    meta = dict(
        seed=751311,
        steps=i,
        exact=hit,
        frames=len(strings),
        min_symbol=prob,
        source=digest(Path(__file__)),
        model=digest(ROOT / "affective_voice.py"),
        sha256=digest(path),
        params=sum(t.numel() for t in model.parameters()),
        scope="Finite frame fit only. No open generation claim.",
    )
    (ROOT / "results" / "affective_voice.json").write_text(
        json.dumps(meta, indent=2) + "\n", encoding="utf8"
    )


if __name__ == "__main__":
    train()

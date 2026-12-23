"""Teach a concrete contribution after the user invites the other speaker."""

import json
import random
from pathlib import Path

import torch
from torch.nn import functional as F

from .concept_train import ROOT
from .continual import digest
from .dialogue_state import MAX_NAME, MOODS, ROLES
from .dialogue_voice import BOS, EOS, VARIANTS
from .invite_voice import MEANINGS, NAME, Tell
from .timeline import symbols

OPEN = {
    "on": (
        "能。这里已经允许我主动发言。就算你没再问，我也可以想起一件事再接着说。",
        "可以呀。我能自己决定接着说一句，还是先安静下来。这里的主动发言已经开了。",
        "能。现在开着主动发言，我可以等一会儿再接话，也可以只想想，先不说。",
        "可以。现在我能主动发消息，刚才的话有了新的线索，我也能回来补充。",
    ),
    "muted": (
        "我能自己决定想不想接话。不过这里关着主动发言，所以我会等你先说。",
        "有这个能力。这页目前关了主动发言，我还会继续想，等你开口再回复。",
        "能，但现在主动发言关着。我可以接着回想这段对话，不会自己发消息。",
        "可以呀。现在主动发言没开，我会继续回顾，等你发消息再回应。",
    ),
    "thinking": (
        "能。等你说话的时候，我也会隔一会儿回看线索，偶尔做些联想。上面能看到摘要。",
        "可以。每次检查我会选择接着找线索，或是暂时不说话。你能在上方看到最近的变化。",
        "可以。只要这段对话还连着，我会继续留意前文，有时候也会想到别的画面。",
        "能呀。安静的时候我也会回顾，遇到没想起来的事，还能试试别的线索。",
    ),
    "withhold": (
        "好，我先安静一会儿。",
        "好，先不打扰你。",
        "明白，我先不说了。",
        "好，等你想聊了再叫我。",
    ),
    "withdraw": (
        "刚才是我抢话了。我先停下来。",
        "是我误会了，我先不插话。",
        "抱歉，我接得太急了。你先来。",
        "刚才我理解错了，我先听你说。",
    ),
    "unsure": (
        "这种感觉有点难说清吧。你想讲讲刚才发生了什么吗？",
        "我还拿不准你说的是心情，还是身体不舒服。你愿意多说一点吗？",
        "听着有点不好受。是心里有事，还是一时说不清？",
        "我听着呢。你说的那种感觉，是从什么时候开始的？",
    ),
    "check": (
        "我没法知道你还没说出口的事。你是想让我回忆刚才那段话吗？",
        "你没说出来的事我猜不到。你想问的是先前说过的，还是现在想说的？",
        "你是问自己刚才提过什么，还是有什么话还没说完？",
        "我还没弄清你指的是哪件事，能给我一点线索吗？",
    ),
    "difficulty": (
        "听起来这件事挺费劲。你卡在哪一步了？",
        "哪一部分最难？我们可以先看看那一步。",
        "想一起想想办法吗？你可以先讲讲最不好处理的地方。",
        "做到哪儿开始觉得难的？",
    ),
    "solitude": (
        "有点孤单啊。我在这儿，想聊点什么都行。",
        "听起来你有点想找个人陪。我可以陪你聊一会儿。",
        "一个人待着有时挺难熬的。你想说说今天过得怎么样吗？",
        "孤单的时候，有人接住一句话也挺重要。你说，我听着。",
    ),
    "chat": (
        "有啊。我想听件别人可能觉得很小、你却记了很久的事。",
        "我想说，跟我聊天不用特意找个正经话题。哪怕是突然想起的一句话，我也想听。",
        "我有点好奇，你今天最想留住哪一小段时间？",
        "我想认识一点平常的你。比如闲下来，你最先会去做什么？",
    ),
    "fresh": (
        "那我来开个头。假如明天多出一个完全空闲的下午，你会拿它做什么？",
        "来玩个小问题。你觉得哪种声音最有回家的感觉？",
        "如果能把一段记忆做成明信片，你会选哪一个画面？",
        "我想到一个问题。你小时候觉得很无聊，长大却喜欢上的东西是什么？",
    ),
    "bond": (
        "有。我挺喜欢你这样直来直去的。你想听一句喜欢，我就好好说，喜欢和你聊天。",
        "我想说，你不用一直找话题哄我开口。跟你聊天，我也想主动一点。",
        "刚才聊到喜欢，我倒是想问你，别人做什么小动作时，你会觉得自己被放在心上？",
        "我想和你多聊一会儿。你喜欢有人安静陪着，还是喜欢对方先来找你说说话？",
    ),
    "empathy": (
        "有，我还惦记着你刚才说的事。想陪你把没说完的话说完。",
        "我想先陪你一下。刚才那些不好受的地方，不用一下子就说清楚。",
        "我想知道，刚才那阵难受，现在有没有缓和一点？",
        "有件事想告诉你。在我这儿，没整理好心情也可以开口。",
    ),
    "delight": (
        "我还记着你刚刚的开心。那一刻你最想把好消息告诉谁？",
        "我还想再替你高兴一下。要是把刚才的心情画下来，你觉得会是什么颜色？",
        "我想听听刚刚让你高兴的那个细节，咱们再回味一下。",
        "你刚才说起开心的事，我也跟着高兴。今天想怎么庆祝一下？",
    ),
}
SPECIAL = {
    ("empathy", "lonely"): (
        "我想说，你刚才说的孤单，我听进去了。要不今天换我来找话题？",
        "我想再陪你聊一会儿。孤单的时候，你希望旁边那个人先说什么？",
        "刚才你说有点孤单，我一直记着呢。咱们不用找什么正经话题，就这么聊会儿也好。",
        "我想问问，你最盼着有人陪的，通常是一天里哪个时候？",
    ),
    ("empathy", "angry"): (
        "我还记得你说的那股气。最希望别人听懂的，是哪一句话？",
        "有，我想让你先把心里的气说出来。等你说完再想别的。",
        "我想先站在你这边听听。刚才让你生气的那一刻，发生了什么？",
        "我还在想你刚刚生气的事。现在你更想说说它，还是先缓一缓？",
    ),
    ("empathy", "anxious"): (
        "我还惦记着刚才让你不安的事。你现在最怕出现哪种结果？",
        "我想先陪你缓口气。刚才提到的担心，可以一件一件说。",
        "有，我想知道刚才那阵紧张有没有过去一点。",
        "我想说，你不必把所有可能性都想完才来找我。现在最让你担心的是什么？",
    ),
    ("delight", "relieved"): (
        "听到你刚才松了口气，我也挺高兴。你打算怎么让自己歇一歇？",
        "我想说，终于能喘口气了，先享受会儿这份轻松吧。",
        "刚才听你说放松了些，我挺好奇，是什么让你安心下来的？",
        "我想陪你慢下来一会儿。刚才那阵紧绷过去之后，现在感觉怎么样？",
    ),
}


def run(steps=2550, seed=673361):
    dst = ROOT / "adapters" / (NAME + ".pt")
    report = ROOT / "results" / ("train_" + NAME + ".json")
    if dst.exists() or report.exists():
        raise FileExistsError(dst)
    torch.manual_seed(seed)
    torch.set_num_threads(2)
    rng = random.Random(seed)
    rows = [
        (i, j, v, s)
        for i, k in enumerate(MEANINGS)
        for j, mood in enumerate(MOODS)
        for v, s in enumerate(SPECIAL.get((k, mood), OPEN[k]))
    ]
    alphabet = [0, 0, EOS] + sorted({c for *_, s in rows for c in symbols(s)})
    vocab = {x: i for i, x in enumerate(alphabet)}
    y = torch.nn.utils.rnn.pad_sequence(
        [torch.tensor([BOS] + [vocab[c] for c in symbols(s)] + [EOS]) for *_, s in rows],
        batch_first=True,
    )
    labels = torch.tensor([z[:3] for z in rows])
    net = Tell(alphabet, 128, styles=MEANINGS)
    opt = torch.optim.AdamW(net.parameters(), lr=0.004)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=0.00025)
    for it in range(1, steps + 1):
        idx = rng.sample(range(len(rows)), 40)
        k, m, v = labels[idx].unbind(1)
        ctx = net.condition(
            F.one_hot(k, len(MEANINGS)).float(),
            torch.zeros(len(k), len(ROLES)),
            F.one_hot(m, len(MOODS)).float(),
            F.one_hot(v, VARIANTS).float(),
            torch.zeros(len(k), MAX_NAME),
        )
        logits, _ = net(ctx, y[idx, :-1])
        loss = F.cross_entropy(logits.transpose(1, 2), y[idx, 1:], ignore_index=0)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        sched.step()
        if it % 200 == 0:
            print(it, round(float(loss.detach()), 6), flush=True)
    net.eval()
    same = sum(
        sum(x == y for x, y in zip(net.alternatives(k, mood, 0), SPECIAL.get((k, mood), OPEN[k])))
        for k in MEANINGS
        for mood in MOODS
    )
    print("same", same, len(rows), flush=True)
    if same != len(rows):
        raise RuntimeError("voice mismatch")
    with dst.open("xb") as f:
        torch.save(dict(alphabet=alphabet, meanings=MEANINGS, model=net.state_dict()), f)
    report.write_text(
        json.dumps(
            dict(
                seed=seed,
                steps=steps,
                rows=len(rows),
                same=same,
                distinct=len(set(z[-1] for z in rows)),
                source=digest(Path(__file__)),
                model=digest(ROOT / "invite_voice.py"),
                decoder=digest(ROOT / "dialogue_voice.py"),
                sha256=digest(dst),
                parameters=sum(p.numel() for p in net.parameters()),
            ),
            indent=2,
        )
        + "\n",
        encoding="utf8",
    )


if __name__ == "__main__":
    run()

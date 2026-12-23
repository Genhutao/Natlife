"""Separate the realization of an utterance from the event or testimony it refers to."""

import json
from pathlib import Path

import torch
from torch.nn import functional as F

from .concept_train import ROOT
from .continual import digest
from .purpose_voice import LABELS, NAME, PROFILES, ROLES, SLOTS, VARIANTS, Voice

TERMS = {
    "meaning": "我有没有真正听懂",
    "speed": "我答得有多快",
    "choice": "我会不会自己拿主意",
    "precision": "我能不能照要求做对",
    "attention": "我有没有用心听",
    "memory": "我还记不记得前面的话",
    "response": "我会有什么反应",
    "trial": "做个小测试",
    "playful": "逗我玩",
    "companionship": "找个伴聊两句",
}
WORDS = {
    "speak": [
        "会呀。我能在这里用文字跟你聊天。",
        "会，我能读你的消息，也能打字回你。",
        "会呀，你发的字我看得到。",
    ],
    "read": [
        "能读懂一些。要是我理解偏了，你可以直接指出来。",
        "能理解不少，不过有时候我也会会错意。",
        "能，但不一定每次都懂得准。",
    ],
    "ask": [
        "想呀。你提到E，是想让我注意什么？",
        "好奇呀，怎么会特意拿E问我？",
        "我想听听，你当时为什么会想到E？",
    ],
    "guess": [
        "拿E来说，我猜你在意的是「V」。猜得对吗？",
        "我猜和「V」有关，所以才提起E。是这样吗？",
        "说到E，我想到一种可能，是「V」吗？",
    ],
    "uncertain": [
        "我记得你提过E。至于为什么，我还没听你确定下来。",
        "E我还记得。你当时为什么问，我不敢替你下结论。",
        "我知道你说的是E，背后的用意还拿不准。",
    ],
    "confirm": ["那我明白了，你确认的是「V」。", "嗯，这回你点头的是「V」。", "好，原来你指的是「V」。"],
    "refute": [
        "好，你刚才排除了「V」，我不再按这个猜。",
        "我猜偏了，先把「V」排除。",
        "收到，「V」这个猜法不对。",
    ],
    "replace": [
        "明白了，你说的重点是「V」，「N」这个解释得划掉。",
        "哦，我听清了。你在意「V」，已经排除了「N」。",
        "好，去掉「N」。你说的是「V」。",
    ],
    "state": ["原来你想说的是「V」呀。", "好，这回听明白了，重点在「V」。", "嗯，原来是「V」。"],
    "withdraw": [
        "好，前面那个解释我收回，先不认定你的用意。",
        "明白，刚才的说法不算数了。",
        "好，我不会再沿用刚才那个理由。",
    ],
    "suppose": [
        "可以先假设是「V」。这跟你本来的想法一样吗？",
        "那就先把「V」当作一种可能。",
        "如果是「V」，我就有点明白了。不过这还只是个假设。",
    ],
    "attribute": [
        "我听到了别人提的「V」。你自己怎么看？",
        "有人提到「V」。你自己的想法也是这样吗？",
        "那是别人的说法。我还不知道你是不是也在意「V」。",
    ],
    "exclude": ["你排除过「N」。", "我记得你说过，跟「N」无关。", "你否认的是「N」。"],
    "negative": [
        "知道了，先排除「N」。你真正好奇的是什么？",
        "那「N」就先划掉。你想看的是哪一点呢？",
        "嗯，跟「N」没关系。那是为什么呀？",
    ],
    "denied": [
        "你只排除了「N」，真正的理由我还不确定。",
        "我还不知道确切原因，只记得你否认了「N」。",
        "我知道跟「N」无关。剩下的还得听你说。",
    ],
    "recall": [
        "记得。提到E的时候，你说自己在意的是「V」。",
        "你当时说的是「V」，说的就是E这件事。",
        "说到E，我记得你给的理由是「V」。",
    ],
    "speculation": [
        "「V」只是我猜的。你还没说到底对不对。",
        "我猜过「V」，但你还没有确认。",
        "我想到过「V」这种可能，还不能当作你的理由。",
    ],
    "maybe": [
        "你曾假设过「V」，我还不知道你是不是真的这么想。",
        "「V」是你举过的一个假设。实际的理由还不清楚。",
        "我记得你提过「V」这种可能，没说一定是这样。",
    ],
    "check": [
        "「V」有这个可能，但我还不敢肯定。",
        "你是说「V」吗？我没有把握。",
        "我考虑过「V」这种可能，还得听你确认。",
    ],
    "known": ["嗯，你确实说过是「V」。", "是的，我记得你已经说过「V」。", "对，你确认过「V」。"],
    "conflict": [
        "你之前说的是「V」。现在提到「N」，是想改一下吗？",
        "我记的还是「V」。你想换成「N」吗？",
        "「N」跟你之前说的「V」有点不同。你怎么想？",
    ],
    "missing": [
        "你要问的是哪件事的缘由呀？",
        "我没找准你指的是哪一次，能再给点线索吗？",
        "你指的是刚才哪件事？",
    ],
    "used": [
        "这件事上，我还没听你明确否定过哪个理由。",
        "你具体排除过什么，我没有把握。",
        "我没记到你明确否认的理由。",
    ],
    "unchanged": [
        "嗯，去掉「N」。你之前说的是「V」。",
        "「N」已经排除了。我记得你确认的是「V」。",
        "明白，你讲过「V」，也排除了「N」。",
    ],
    "open": [
        "你拿E问我时，更在意什么呀？「N」我就不猜了。",
        "除了你排除的「N」，E里还有什么是你想让我留意的？",
        "我好奇的是你为什么偏偏提起E。「N」我已经排除了。",
    ],
    "provoked": [
        "说到E，我还想听听你会怎么判断我做得好不好。",
        "那我想问问，提起E的那一刻，你希望我怎么回应？",
        "你当时提到E，最期待我做什么呀？",
    ],
    "pending": [
        "你刚才提的是E，我还没实际算。",
        "说的是E吧？这题我还没算。",
        "我听到了E这道题，还没动手算。",
    ],
    "done": ["我刚才算过的是E。", "算过，刚才那道题是E。", "我做了E这道题。"],
}
MORE = {
    "cat": {
        "ask": [
            "想呀喵，怎么会想到拿E问我？",
            "（耳朵一动）E里面藏着什么小心思呀？",
            "有点好奇喵，你为什么偏偏问E啊？",
        ],
        "guess": [
            "（歪头）E嘛……我猜是「V」，对不对喵？",
            "喵，我猜和「V」有关，所以你才提起E？",
            "拿E来问我，难道跟「V」有关？我猜的喵。",
        ],
        "state": ["原来是「V」呀，喵。", "喵，我明白了，你在意「V」。", "（动动耳朵）重点是「V」呀。"],
        "speak": ["会喵。你打字，我也能打字跟你聊。", "会说话呀，喵～", "喵呜，我能用文字和你聊天。"],
        "negative": [
            "喵，先排除「N」。那你想看什么呀？",
            "好喵，跟「N」没关系。真正的原因呢？",
            "（歪头）好，去掉「N」。那是为什么呀？",
        ],
        "confirm": ["喵，你是说「V」呀。", "原来是「V」，喵。", "我听清啦，你确认的是「V」，喵。"],
    },
    "knight": {"ask": ["阁下，E有何深意？", "请讲，为何要问E？", "我想听听，阁下为什么提到E？"]},
    "villain": {
        "ask": [
            "哼，那就说吧。提起E有何用意？",
            "我很好奇，你拿E想试探什么？",
            "E有什么玄机？说来听听。",
        ]
    },
}
# Ranking supervision for a conjecture. Never used to bind a fact.
PRIOR = {
    "math": ["precision", "speed", "response"],
    "offered": ["choice", "response", "meaning"],
    "unresolved": ["meaning", "response", "attention"],
    "chosen": ["choice", "meaning", "response"],
    "copy": ["precision", "attention", "response"],
    "note": ["memory", "attention", "response"],
}


def run():
    torch.set_num_threads(2)
    torch.manual_seed(748198)
    dst = ROOT / "adapters" / (NAME + ".pt")
    report = ROOT / "results" / ("train_" + NAME + ".json")
    if dst.exists() or report.exists():
        raise FileExistsError(dst)
    args = Voice.inputs()
    lines = [
        MORE.get(ROLES[i], {}).get(list(SLOTS)[j], WORDS[list(SLOTS)[j]])[k]
        for i, j, k in args[0].tolist()
    ]
    labels = [TERMS[k] for k in LABELS]
    alphabet = chr(0) + "".join(sorted(set("".join(lines + labels))))
    w = max(map(len, lines)) + 1
    v = max(map(len, labels)) + 1

    def encode(rows, n):
        return torch.tensor([[alphabet.index(c) for c in line.ljust(n, chr(0))] for line in rows])

    x = encode(lines, w)
    y = encode(labels, v)
    prob = torch.zeros(len(args[2]), len(LABELS))
    for row, (i, j) in enumerate(args[2].tolist()):
        for k, key in enumerate(PRIOR[PROFILES[i]]):
            prob[row, LABELS.index(key)] = (0.6, 0.28, 0.12)[k]
    net = Voice(alphabet, w, v)
    opt = torch.optim.AdamW(
        [
            {"params": net.views.parameters(), "lr": 0.008},
            {"params": net.motives.parameters(), "lr": 0.032},
            {"params": net.hypothesis.parameters(), "lr": 0.05},
        ]
    )
    streak = 0
    for step in range(1, 1001):
        a, b, c = net(*args)
        loss = (
            F.cross_entropy(a.transpose(1, 2), x)
            + F.cross_entropy(b.transpose(1, 2), y)
            + F.cross_entropy(c, prob)
        )
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        matches = (x == a.argmax(-1)).all(1).sum().item()
        ok = (
            matches == len(lines)
            and (y == b.argmax(-1)).all()
            and c.topk(3).indices.eq(prob.topk(3).indices).all()
        )
        streak = streak + 1 if ok else 0
        if step % 75 == 0:
            print(step, matches, len(lines), flush=True)
        if streak >= 25:
            break
    else:
        raise ValueError("unfit voice")
    net.eval().cache()
    with dst.open("xb") as f:
        torch.save(
            dict(
                model=net.state_dict(),
                alphabet=alphabet,
                width=w,
                phrase=v,
                schema=(ROLES, SLOTS, LABELS, PROFILES, VARIANTS),
            ),
            f,
        )
    info = dict(
        seed=748198,
        params=sum(p.numel() for p in net.parameters()),
        steps=step,
        demonstrations=matches,
        distinct=len(set(lines)),
        labels=len(labels),
        profiles=len(PRIOR),
        source=digest(Path(__file__)),
        model=digest(ROOT / "purpose_voice.py"),
        sha256=digest(dst),
    )
    with report.open("x", encoding="utf8") as f:
        f.write(json.dumps(info, indent=2) + "\n")


if __name__ == "__main__":
    run()

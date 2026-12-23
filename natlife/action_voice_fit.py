"""Supervised realization and operand-pointer training, never accessed at inference."""

import json
import random
from time import monotonic

import torch
from torch.nn import functional as F

from .action_voice import ANGLES, NAME, ActionVoice
from .concept_train import ROOT
from .continual import digest
from .dialogue_state import MAX_NAME, MOODS, ROLES
from .dialogue_voice import BOS, EOS, VARIANTS
from .timeline import symbols

LANGUAGE = {
    "curious": [
        "想呀。刚才你怎么会想到这么做？",
        "我也正好奇呢。你当时是怎么想的？",
        "想知道。这里面有什么缘故吗？",
        "当然想听。你为什么会这样问呀？",
    ],
    "copy": [
        "想呀。刚才为什么让我原样说一遍？",
        "我好奇呢。你让我照着念，是有什么用意吗？",
        "想知道呀。怎么突然想让我重复一遍？",
        "想啊，为什么特意让我照原话说？",
    ],
    "math": [
        "想呀，你刚刚怎么会想到让我算这道题？",
        "我有点好奇。刚才为什么让我算那个数？",
        "想听。你把这道题给我算，是有什么用意吗？",
        "想知道呀，刚刚那道计算题有什么特别的地方吗？",
    ],
    "note": [
        "好奇呀，为什么那件事值得特意记下来？",
        "想听。你刚刚让我记下那件事，是有什么缘故吗？",
        "想啊，刚才那件事有什么特别的地方吗？",
        "好奇。你为什么希望我记着那件事呀？",
    ],
    "unknown": [
        "我还不知道原因，想听你自己说。",
        "原因我还不清楚。愿意告诉我吗？",
        "你当时的想法我还拿不准。为什么呀？",
        "我不确定你的用意。你愿意讲讲吗？",
    ],
    "missing": [
        "我还没对上你说的是哪一次。能提醒我一下吗？",
        "我没想起来你指的那件事。能给我一点线索吗？",
        "我还没找到对应的那一回。你指的是哪次呀？",
        "是哪一次呢？我没把它和刚才的事对上。",
    ],
    "self_copy": [
        "你刚才让我照着说，我就按原话重复了一遍。",
        "刚才你让我复述，所以我没改动那句话。",
        "因为你当时让我原样说一遍。",
        "我照着你刚才的复述要求说的。",
    ],
    "self_math": [
        "刚才你问了一个计算问题，我想先把结果算出来。",
        "你刚刚问了道算术题，我就算了一下。",
        "我把前面那句理解成了请我算出结果。",
        "刚才我理解你是在问计算结果，所以算了算。",
    ],
    "self_note": [
        "我把刚才那段当作一件经历记了下来，方便以后再聊到。",
        "我是想留个线索，下次聊起来还能想起一点。",
        "我想把那件事和你说的细节连上，之后好回想。",
        "刚才听起来像一段经历，我就给它留了个记号。",
    ],
    "self_initiative": [
        "我刚才又想到一点，就主动补了一句。",
        "先前我想再聊两句，就自己接了话。",
        "我刚刚有了个想分享的念头，就又开口了。",
        "刚才我自己想再说点什么，就发了那条。",
    ],
    "guess_copy": [
        "我猜，你是想看看我会不会擅自改掉原话？",
        "让我猜猜，是想试试我能不能照原样说吗？",
        "也许是想看看我会照着念，还是顺手回答了它？",
        "我猜，你想看我能不能只复述，不多加一句？",
    ],
    "guess": [
        "我猜，是想看看我会怎么反应？",
        "会不会是想试试我有没有听懂？我不确定。",
        "我先猜一个，你想看看我会怎么接话，对吗？",
        "也许你只是想逗我一下？猜得对不对？",
    ],
    "release": [
        "好，这个先留个悬念。",
        "嗯，等你哪天想说了再听。",
        "那我先不问啦。",
        "好呀，那就先保密。",
    ],
    "retract": [
        "好，先前那个理由我收回。你的用意我还不清楚。",
        "明白，刚才那条理由不算了。",
        "是我记岔了，之前那个原因先作废。",
        "好，我不再把那个理由当成你的意思。",
    ],
    "deny_guess": [
        "看来我没猜中。那会是什么呢？",
        "好，我猜错啦。想听听你的说法。",
        "猜偏了，我先不乱猜了。",
        "我刚才想岔了。你愿意揭晓吗？",
    ],
    "precision": [
        "原来你是想看我能不能按要求做对。",
        "懂了，你在看我能不能准确照做。",
        "哦，原来你想试试我执行得准不准。",
        "明白了，你关心的是我能不能照要求做对。",
    ],
    "attention": [
        "原来你想知道我有没有留意前面的话。",
        "哦，是想看看我有没有记住刚才的内容。",
        "你是想试试我能不能注意到前面的细节啊。",
        "明白了，你是在看我有没有跟上前面的对话。",
    ],
    "playful": [
        "原来就是想玩一下呀。",
        "哈，原来是图个好玩。",
        "哦，原来你是随兴逗我一下。",
        "懂啦，刚才就是玩一玩。",
    ],
    "response": [
        "哦，你想看看我会怎么接招。",
        "原来你是好奇我会有什么反应。",
        "你想看我怎么回应呀。和你预想的一样吗？",
        "懂啦，刚才是想看看我的反应。",
    ],
    "unspecified": [
        "原来是在做个小测试。你最想看哪一点？",
        "哦，是想试试我呀。你在看什么表现呢？",
        "原来你是在测试。结果和你预想的一样吗？",
        "明白了，刚才是个测试。你想测的是哪一项？",
    ],
    "meow": ["喵呜～我在呢。", "喵～听见啦。", "喵喵，接住你这声啦。", "喵？我也小小声回你一下。"],
    "bark": ["汪～收到。", "汪汪，我也来一声。", "汪！我在呢。", "汪呜～听到啦。"],
    "play": ["我也来学一声。", "嘿，这声音还挺有节奏。", "我听见啦。", "我也来凑个热闹。"],
    "laugh": [
        "哈哈，什么这么好笑？",
        "嘿嘿，笑什么呢？",
        "哈哈哈，讲给我听听？",
        "你这一笑，我也想知道笑点在哪儿了。",
    ],
    "meow_pending": [
        "喵～我也回你一声。刚才那个谜底，等你想讲了再听。",
        "喵呜，我先跟着叫一声。那个原因可以慢慢说。",
        "喵喵～先玩一会儿也行，谜底不急着揭。",
        "喵～听见啦。刚才那件事你想讲的时候我再听。",
    ],
    "recall_precision": [
        "你说是想看看我能不能准确照做。",
        "我记得你说过，是为了试我能不能按要求做对。",
        "按你刚才的说法，你在看我执行得准不准。",
        "你刚才说，想试试我能不能照要求做对。",
    ],
    "recall_attention": [
        "你说是想看我有没有留意前面的内容。",
        "我记得你说过，是想试我有没有在认真听。",
        "你之前说想看我能不能注意到前文。",
        "刚才你说是想知道我有没有跟上前面的话。",
    ],
    "recall_playful": [
        "你说是图个好玩。",
        "记得，刚才你说只是想玩一下。",
        "你说过，那次就是随兴玩玩。",
        "你刚才讲过，就是为了好玩呀。",
    ],
    "recall_response": [
        "记得，你说想看看我的反应。",
        "你刚才说是好奇我会怎么回应。",
        "你之前说过，是想看我怎么接话。",
        "我记得你说是想看看我会有什么反应。",
    ],
    "recall_unspecified": [
        "你说是做个测试，具体测什么我还不确定。",
        "记得，你说想试试我，没说具体看哪一项。",
        "你说过是个测试。我还不清楚你要测的细节。",
        "我记得你说想考考我，具体的目的还不清楚。",
    ],
}
WITH_NAME = {
    "copy": [
        "想啊。你为什么特意让我复述「#」呀？",
        "我挺好奇的，你让我原样说「#」，是有什么用意吗？",
        "想知道呀。为什么偏偏选了「#」让我照着念？",
        "想听！刚才你让我重复「#」，是怎么想到的呀？",
    ],
    "self_copy": [
        "因为你刚才让我复述「#」，我就照着说了。",
        "你当时让我把「#」照原样说一遍呀。",
        "我是在照你的要求复述「#」。",
        "你让我重复的是「#」，所以我把它原样念了出来。",
    ],
    "guess_copy": [
        "我猜，你选「#」是想看我会不会自己添点别的？",
        "让我猜猜，你想看我能不能一字不差地说出「#」？",
        "也许你想看我会把「#」当作原话，还是接着聊？",
        "我猜是为了试试我能不能只说「#」，对吗？",
    ],
    "play": ["「#」～我也学一下。", "我也来一声，#！", "#～对上暗号了吗？", "嘿，#，我跟上啦。"],
}


def course():
    for i, angle in enumerate(ANGLES):
        for v, s in enumerate(LANGUAGE[angle]):
            yield i, MOODS.index("neutral"), v, 0, s
        for size in range(1, MAX_NAME + 1):
            for v, s in enumerate(WITH_NAME.get(angle, ())):
                yield i, MOODS.index("neutral"), v, size, s


def run(steps=3000, seed=283197):
    dst = ROOT / "adapters" / (NAME + ".pt")
    report = ROOT / "results" / ("train_" + NAME + ".json")
    if dst.exists() or report.exists():
        raise FileExistsError(dst)
    torch.set_num_threads(2)
    torch.manual_seed(seed)
    rng = random.Random(seed)
    rows = list(course())
    alphabet = [0, 0, EOS] + sorted({x for *_, s in rows for x in symbols(s.replace("#", ""))})
    vocab = {x: i for i, x in enumerate(alphabet)}
    labels = torch.tensor([a[:4] for a in rows])
    ys = []
    for *_, n, s in rows:
        seq = [BOS]
        for c in symbols(s):
            if c == ord("#") + 8:
                seq.extend(range(len(alphabet), len(alphabet) + n))
            else:
                seq.append(vocab[c])
        ys.append(torch.tensor(seq + [EOS]))
    targets = torch.nn.utils.rnn.pad_sequence(ys, batch_first=True)
    m = ActionVoice(alphabet, 144, styles=ANGLES)
    groups = [
        [i for i, a in enumerate(rows) if a[0] == k and bool(a[3]) == copy]
        for k in range(len(ANGLES))
        for copy in (True, False)
    ]
    groups = [g for g in groups if g]
    opt = torch.optim.AdamW(m.parameters(), lr=0.0038, foreach=False)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=0.0002)
    log = []
    start = monotonic()
    for step in range(1, steps + 1):
        batch = [rng.choice(rng.choice(groups)) for _ in range(36)]
        style, mood, v, size = labels[batch].unbind(1)
        ctx = m.condition(
            F.one_hot(style, len(ANGLES)).float(),
            torch.zeros(len(style), len(ROLES)),
            F.one_hot(mood, len(MOODS)).float(),
            F.one_hot(v, VARIANTS).float(),
            (torch.arange(MAX_NAME)[None, :] < size[:, None]).float(),
        )
        y = targets[batch]
        pred, _ = m(ctx, y[:, :-1])
        loss = F.cross_entropy(pred.transpose(1, 2), y[:, 1:], ignore_index=0)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        sched.step()
        if step == 1 or step % 220 == 0:
            row = dict(
                step=step, loss=round(float(loss.detach()), 6), elapsed=round(monotonic() - start, 2)
            )
            log.append(row)
            print(row, flush=True)
    m.eval()
    test = "杏花河边许愿小摊"
    exact = sum(m.express(ANGLES[i], v, test[:n]) == s.replace("#", test[:n]) for i, j, v, n, s in rows)
    info = dict(
        seed=seed,
        steps=steps,
        rows=len(rows),
        wordings=len({a[-1] for a in rows}),
        reproduced=exact,
        parameters=sum(p.numel() for p in m.parameters()),
        log=log,
        source={
            x: digest(ROOT / x) for x in ("dialogue_voice.py", "action_voice.py", "action_voice_fit.py")
        },
    )
    print("free generation on training conditions", exact, len(rows), flush=True)
    if exact != len(rows):
        raise RuntimeError("voice has generation errors")
    with dst.open("xb") as f:
        torch.save(dict(model=m.state_dict(), alphabet=alphabet, styles=ANGLES, moods=MOODS), f)
    report.write_text(json.dumps(dict(info, sha256=digest(dst)), indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    run()

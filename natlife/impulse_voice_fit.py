"""Teach social continuation, including a learned pointer to an optional event cue."""

import json
import random
from time import monotonic

import torch
from torch.nn import functional as F

from .concept_train import ROOT
from .continual import digest
from .dialogue_state import MAX_NAME, MOODS, ROLES
from .dialogue_voice import BOS, EOS, VARIANTS
from .impulse import MOTIVES
from .impulse_voice import NAME, Voice
from .timeline import symbols

LANGUAGE = {
    "concern": (
        "我还是有点挂念你。现在好些了吗？",
        "有句话刚才没来得及说，你不用急着把自己调整好。",
        "我还在。要是有些话刚才没说完，可以慢慢说。",
        "刚刚那些话我还记着。想让我陪你坐一会儿吗？",
    ),
    "delight": (
        "我又想起你刚才说的好消息了。最开心的是哪个瞬间呀？",
        "嘿，还想再替你高兴一会儿。",
        "我有点好奇，你最想把这份开心分享给谁？",
        "忍不住再说一句，真替你开心！",
    ),
    "company": (
        "安静了一会儿，我有点想和你聊聊了。",
        "你要是还不想说话，咱们就再坐一会儿。",
        "我又冒出一个小问题。今天有没有什么很小、却让你挺在意的事？",
        "突然想问问你，这会儿想听个小故事吗？",
    ),
    "curiosity": (
        "刚才那件事，你最想接着聊哪一段？",
        "我又想起刚才的话题了。后来怎么样了？",
        "还有一点我挺好奇，当时你是怎么想的？",
        "要不要接着聊聊刚才那件事？",
    ),
    "imagination": (
        "刚才走了会儿神，脑海里冒出这么个画面。",
        "忽然想到一个有趣的画面。",
        "有个小小的想象想和你分享。",
        "刚刚我在想象这样一幕。",
    ),
}
TONE = {
    ("concern", "sad"): (
        "刚才听你说难过，我还有点放心不下。",
        "如果这会儿还是不好受，也不用勉强打起精神。",
        "我又想起你说的那些话了。你愿意说，我就继续听。",
        "刚才那阵难过，现在缓过来一点了吗？",
    ),
    ("concern", "lonely"): (
        "刚才听你说孤单，我想再陪你一会儿。",
        "要不我们随便聊点什么？连开场白都省了。",
        "我还在这里。你想聊，或者想安静待着，都行。",
        "忽然有点想知道，要是有人坐在旁边，你最想说什么？",
    ),
    ("concern", "angry"): (
        "我还想着刚才让你生气的事。最让你过不去的是哪一点？",
        "不必急着消气。你要是还想说，我在听。",
        "我想了想，刚才也许更重要的是听你把话说完。",
        "刚才那股气，现在缓过来些了吗？",
    ),
    ("concern", "anxious"): (
        "我还惦记着让你紧张的事。这会儿心里松一点了吗？",
        "有点放心不下你。最担心的那一部分，你想再聊聊吗？",
        "我还在。那些让你不安的事，可以一件件慢慢说。",
        "你这会儿是想分分心，还是接着说刚才担心的事？",
    ),
    ("delight", "relieved"): (
        "听你说松了口气，我也替你放松了些。",
        "回想一下，最让你如释重负的是哪一刻？",
        "我还有点好奇，放松下来之后你最想做什么？",
        "终于能缓一缓了。哪怕什么都不做也挺好。",
    ),
}
TOPIC = (
    "刚才提到「#」，有什么细节是你最想记住的？",
    "还有件事我挺好奇，关于「#」你还记得什么？",
    "脑子里又转回「#」了。那次给你留下了什么印象？",
    "说到「#」，我还想听听那时的事。",
)


def course():
    for i, m in enumerate(MOTIVES):
        for j, mood in enumerate(MOODS):
            for v, s in enumerate(TONE.get((m, mood), LANGUAGE[m])):
                yield i, j, v, 0, s
            if m == "curiosity":
                for size in range(1, MAX_NAME + 1):
                    for v, s in enumerate(TOPIC):
                        yield i, j, v, size, s


def run(steps=2200, seed=719358):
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
    m = Voice(alphabet, 144, styles=MOTIVES)
    groups = [
        [i for i, a in enumerate(rows) if a[0] == k and bool(a[3]) == copy]
        for k in range(len(MOTIVES))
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
            F.one_hot(style, len(MOTIVES)).float(),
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
    exact = sum(
        m.express(MOTIVES[i], MOODS[j], v, test[:n]) == s.replace("#", test[:n])
        for i, j, v, n, s in rows
    )
    info = dict(
        seed=seed,
        steps=steps,
        rows=len(rows),
        wordings=len({a[-1] for a in rows}),
        reproduced=exact,
        parameters=sum(p.numel() for p in m.parameters()),
        log=log,
        source={
            x: digest(ROOT / x)
            for x in ("dialogue_voice.py", "impulse_voice.py", "impulse_voice_fit.py")
        },
    )
    print("free generation on training conditions", exact, len(rows), flush=True)
    if exact != len(rows):
        raise RuntimeError("voice has generation errors")
    with dst.open("xb") as f:
        torch.save(dict(model=m.state_dict(), alphabet=alphabet, styles=MOTIVES, moods=MOODS), f)
    report.write_text(json.dumps(dict(info, sha256=digest(dst)), indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    run()

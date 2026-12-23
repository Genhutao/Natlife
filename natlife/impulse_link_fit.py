"""Teach questions about contrasts with two independent evidence spans."""

import json
import random

import torch
from torch.nn import functional as F

from .concept_train import ROOT
from .continual import digest
from .dialogue_state import MAX_NAME, MOODS, ROLES
from .dialogue_voice import BOS, EOS, VARIANTS
from .impulse_link import NAME, PAIRS, LinkVoice
from .timeline import symbols

LANGUAGE = (
    (
        "说到「$」，我还想起你提过「#」。两样放在一起，你会先尝哪样？",
        "「#」和「$」，哪一样更合你口味？",
        "你之前说过「#」，刚才又聊到「$」。这两样里有你特别爱吃的吗？",
        "我有点好奇，「$」跟「#」比起来，你更想再吃哪一种？",
    ),
    (
        "你提过「#」，又说到「$」。这两件事给你的感觉像吗？",
        "「$」让我想起你说过的「#」。你更享受哪一件？",
        "想到「#」和「$」，你最先想起的是哪个瞬间？",
        "「#」和「$」这两件事，你还想再做一次的是哪件？",
    ),
    (
        "聊到「$」，我想起你还去过「#」。两边的气氛有什么不同？",
        "「#」和「$」这两个地方，你对哪里印象更深？",
        "我想起你提过的「#」了。和「$」比，你更喜欢哪边？",
        "「$」和「#」，下次有空的话，你会更想去哪儿？",
    ),
)


def course():
    for k, lines in enumerate(LANGUAGE):
        for v, line in enumerate(lines):
            for n in range(2, MAX_NAME + 1):
                for split in range(1, n):
                    yield k, v, n, split, line


def run(seed=17354, steps=2300):
    dst = ROOT / "adapters" / (NAME + ".pt")
    report = ROOT / "results" / ("train_" + NAME + ".json")
    if dst.exists() or report.exists():
        raise FileExistsError(dst)
    torch.manual_seed(seed)
    torch.set_num_threads(2)
    rng = random.Random(seed)
    rows = list(course())
    alphabet = [0, 0, EOS] + sorted(
        {i for *_, s in rows for i in symbols(s.replace("#", "").replace("$", ""))}
    )
    vocab = {s: i for i, s in enumerate(alphabet)}
    data = []
    for _, _, n, split, line in rows:
        target = [BOS]
        for i in symbols(line):
            if i == ord("#") + 8:
                target.extend(range(len(alphabet), len(alphabet) + split))
            elif i == ord("$") + 8:
                target.extend(range(len(alphabet) + split, len(alphabet) + n))
            else:
                target.append(vocab[i])
        data.append(torch.tensor(target + [EOS]))
    labels = torch.tensor([r[:4] for r in rows])
    targets = torch.nn.utils.rnn.pad_sequence(data, batch_first=True)
    net = LinkVoice(alphabet, 144, styles=PAIRS)
    opt = torch.optim.AdamW(net.parameters(), lr=0.0038, foreach=False)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=0.0002)
    losses = []
    for step in range(1, steps + 1):
        idx = rng.sample(range(len(rows)), 36)
        k, v, n, split = labels[idx].unbind(1)
        ctx = net.condition(
            F.one_hot(k, len(PAIRS)).float(),
            torch.zeros(len(k), len(ROLES)),
            F.one_hot(split - 1, len(MOODS)).float(),
            F.one_hot(v, VARIANTS).float(),
            (torch.arange(MAX_NAME)[None, :] < n[:, None]).float(),
        )
        y = targets[idx]
        logits, _ = net(ctx, y[:, :-1])
        loss = F.cross_entropy(logits.transpose(1, 2), y[:, 1:], ignore_index=0)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        sched.step()
        if step % 230 == 0:
            losses.append(round(float(loss.detach()), 6))
            print(step, losses[-1], flush=True)
    net.eval()
    test = "韭菜花肉馅馄饨汤"
    same = sum(
        net.express(PAIRS[k], test[:cut], test[cut:n], v)
        == s.replace("#", test[:cut]).replace("$", test[cut:n])
        for k, v, n, cut, s in rows
    )
    print("fitted", same, len(rows), flush=True)
    if same != len(rows):
        raise ValueError("failed pointer reproduction")
    with dst.open("xb") as f:
        torch.save(dict(model=net.state_dict(), pairs=PAIRS, alphabet=alphabet), f)
    report.write_text(
        json.dumps(
            dict(
                rows=len(rows),
                same=same,
                wordings=sum(map(len, LANGUAGE)),
                seed=seed,
                steps=steps,
                parameters=sum(p.numel() for p in net.parameters()),
                losses=losses,
                source={
                    p: digest(ROOT / p)
                    for p in ("dialogue_voice.py", "impulse_link.py", "impulse_link_fit.py")
                },
                sha256=digest(dst),
            ),
            indent=2,
        )
        + "\n",
        encoding="utf8",
    )


if __name__ == "__main__":
    run()

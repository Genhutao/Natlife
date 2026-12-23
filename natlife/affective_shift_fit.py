"""Supervised realizations for the state-difference decoder."""

import json
from pathlib import Path

import torch
from torch.nn import functional as F

from .affective_bridge import NAMES
from .affective_memory import FEELINGS
from .affective_shift_voice import END, NAME, SPEECH, VARIANTS, ShiftVoice
from .concept_train import ROOT
from .continual import digest


def rows():
    def record(style, a, b, lines):
        for i, text in enumerate(lines):
            yield [SPEECH.index(style), FEELINGS.index(a), FEELINGS.index(b), i], text

    for act, lines in {
        "invite": ("可以呀，你问吧。", "当然，想问什么？", "嗯，你说，我在听。"),
        "unknown": (
            "之前的感受我还不清楚。",
            "我只知道现在的说法，之前呢？",
            "我还没听到前后两次的感受。",
        ),
        "no_change": ("前后说的是同一种感受。", "听起来心情跟先前一样。", "这两次提到的感受没变。"),
        "delta_both": (
            "你和对方的感受都变了。",
            "两个人的心情都有变化。",
            "你们俩现在的感受都跟之前不同。",
        ),
        "unbound": (
            "我还不确定你说的是哪位。",
            "说的是刚才提到的那个人吗？",
            "我怕弄错人，你说的是谁？",
        ),
    }.items():
        yield from record(act, "unknown", "unknown", lines)
    for person, subject in (("self", "你"), ("peer", "对方")):
        for a, past in NAMES.items():
            yield from record(
                "prior_" + person,
                a,
                "unknown",
                (
                    f"{subject}之前的感受是{past}。",
                    f"先前说的是{subject}{past}。",
                    f"那时候{subject}的心情是{past}。",
                ),
            )
            for b, now in NAMES.items():
                if a == b:
                    continue
                yield from record(
                    "delta_" + person,
                    a,
                    b,
                    (
                        f"是{subject}。之前是{past}，现在是{now}。",
                        f"{subject}的感受有变化，之前是{past}，后来是{now}。",
                        f"变的是{subject}的心情。先是{past}，现在是{now}。",
                    ),
                )


def fit():
    torch.set_num_threads(1)
    seed = 962512
    torch.manual_seed(seed)
    dst = ROOT / "adapters" / (NAME + ".pt")
    if dst.exists():
        raise FileExistsError(dst)
    frames, texts = zip(*rows())
    assert len(set(map(tuple, frames))) == len(frames)
    alphabet = tuple(sorted(set("".join(texts))))
    codes = torch.tensor(frames)
    width = max(map(len, texts)) + 1
    targets = torch.zeros(len(frames), width, dtype=torch.long)
    for i, s in enumerate(texts):
        targets[i, : len(s) + 1] = torch.tensor([alphabet.index(x) + 2 for x in s] + [END])
    model = ShiftVoice(alphabet, width)
    opt = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=0.001)
    for i in range(1, 3101):
        take = torch.randint(len(frames), (64,))
        loss = F.cross_entropy(model(codes[take]).transpose(1, 2), targets[take], ignore_index=0)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        if i % 200 == 0:
            with torch.no_grad():
                prob, symbols = torch.cat([model(x) for x in codes.split(64)]).softmax(-1).max(-1)
                hit = int(((symbols == targets) | (targets == 0)).all(1).sum())
                low = float(prob[targets != 0].min())
            print(i, hit, len(frames), round(low, 4), flush=True)
            if hit == len(frames) and low > 0.91:
                break
    if hit < len(frames) or low < 0.65:
        raise ValueError("voice not learned yet")
    with dst.open("xb") as f:
        torch.save(
            dict(
                model=model.state_dict(),
                alphabet=alphabet,
                width=width,
                labels=(SPEECH, FEELINGS, VARIANTS),
            ),
            f,
        )
    spec = dict(
        seed=seed,
        steps=i,
        exact=hit,
        frames=len(frames),
        min_probability=low,
        source=digest(Path(__file__)),
        implementation=digest(ROOT / "affective_shift_voice.py"),
        sha256=digest(dst),
        scope="Closed training frames; does not measure the reading of events.",
    )
    (ROOT / "results" / (NAME + ".json")).write_text(json.dumps(spec, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    fit()

"""Learn floor control from speech examples and independently sampled interruptions."""

import argparse
import json
import time
from collections import Counter
from random import Random

import torch
from torch.nn import functional as F

from .concept_train import ROOT
from .continual import digest
from .open_utterances import perspective
from .timeline import batch_text, symbols
from .turntaking import ACTIONS, CUES, Floor
from .turntaking_phrases import examples

TRAIN = tuple(examples())


def stream(rng, n):
    held = False
    quiet = False
    codes = []
    decisions = []
    for _ in range(n):
        cue = rng.choices(CUES, weights=(24, 6, 6, 9, 7, 5, 5, 38))[0]
        if cue == "hold":
            held = True
        if cue in ("release", "interrupt"):
            held = False
        if cue != "idle":
            quiet = cue in ("mute", "ack", "limit")
        action = (
            "quiet"
            if held or cue == "mute" or (cue == "idle" and quiet)
            else "single"
            if cue in ("ack", "limit")
            else "pass"
        )
        codes.append(CUES.index(cue))
        decisions.append(ACTIONS.index(action))
    return codes, decisions


def sample(rng):
    if rng.random() < 0.46:
        while True:
            text, kind = perspective(rng)
            if kind not in ("pause", "bye") and len(list(symbols(text))) <= 84:
                return text, "ordinary"
    text, kind = rng.choice(TRAIN)
    if rng.random() < 0.35:
        pre = rng.choice(
            (
                "那个，",
                "我有件事想说。",
                "好啦，",
                "喂，",
                "谢谢你。",
                "小伙伴，",
                "想想还是这样吧，",
                "说实话，",
                "嗯…",
                "改一下，",
                "现在有点忙，",
                "那就，",
                "行了，",
                "今天累了，",
            )
        )
        text = pre + text
    if rng.random() < 0.48:
        text += rng.choice(
            (
                "。",
                "呀",
                "啊。",
                "哦。",
                "！",
                "好吗？",
                "吧",
                "嘛",
                "就这样。",
                "谢谢。",
                "喔",
                "~",
                "呢",
            )
        )
    return text, kind


def train(steps=1550, wide=False, detailed=False):
    if detailed:
        wide = True
        from .turntaking_context import dialogue
        from .turntaking_context import stream as expanded
    if wide:
        from .floor_variation import draw

        steps = 3500 if detailed else 2900
    seed = 72566
    torch.manual_seed(seed)
    torch.set_num_threads(2)
    rng = Random(seed)
    model = Floor(detailed)
    cues = model.cues

    def sequence(rng, n):
        return expanded(rng, n, cues, model.actions) if detailed else stream(rng, n)

    parent = ROOT / "adapters" / "n1_timing.pt"
    weights = torch.load(parent, weights_only=True, map_location="cpu")["model"]
    model.encoder.load_state_dict(
        {k: v for k, v in weights.items() if not k.startswith("label.3.")}, strict=False
    )
    opt = torch.optim.AdamW(
        [
            dict(params=model.encoder.parameters(), lr=0.00065),
            dict(params=[*model.gru.parameters(), *model.choose.parameters()], lr=0.008),
        ]
    )
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=0.00012)
    report = dict(
        parent=digest(parent),
        seed=seed,
        steps=steps,
        parameters=sum(p.numel() for p in model.parameters()),
        phrases=len(TRAIN),
        replay=True,
        log=[],
    )
    start = time.monotonic()
    for i in range(steps):
        rows = [
            (
                dialogue(rng)
                if detailed and rng.random() < 0.31
                else draw(rng)
                if wide and rng.random() < 0.68
                else sample(rng)
            )
            for _ in range(48)
        ]
        ids, lengths = batch_text([q for q, _ in rows])
        ids.masked_fill_((ids >= 8) & (torch.rand(ids.shape) < 0.035), 3)
        target = torch.tensor([cues.index(c) for _, c in rows])
        pred, _, aux = model.encoder(ids, lengths)
        ce = F.cross_entropy(pred, target)
        x, y = zip(*(sequence(rng, 20) for _ in range(32)))
        obs = F.one_hot(torch.tensor(x), len(cues)).float()
        # Vary confidence, keeping the signal and teacher independent of the old dialogue head.
        noise = torch.rand(obs.size(0), obs.size(1), 1) * 0.48
        obs = obs * (1 - noise) + noise * torch.randn_like(obs).softmax(-1)
        scores, _ = model(obs)
        timing = F.cross_entropy(scores.transpose(1, 2), torch.tensor(y))
        loss = ce + timing + 0.003 * aux
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        schedule.step()
        if not i or (i + 1) % 200 == 0 or i == steps - 1:
            row = dict(
                step=i + 1,
                perception=round(float(ce.detach()), 5),
                timing=round(float(timing.detach()), 5),
                elapsed=round(time.monotonic() - start, 2),
            )
            print(row, flush=True)
            report["log"].append(row)
    model.eval()
    name = "n1_exchange" if detailed else "n1_floor_wide" if wide else "n1_floor"
    path = ROOT / "adapters" / (name + ".pt")
    torch.save(dict(cues=cues, actions=model.actions, model=model.state_dict()), path)
    report["sha256"] = digest(path)
    with torch.inference_mode():
        probes = tuple(examples(True))
        pred = model.distribution([q for q, _ in probes]).argmax(-1).tolist()
        report["heldout"] = dict(
            n=len(pred),
            correct=Counter(
                k for (_, k), p in zip(probes, pred) if ("ack" if cues[p] == "hear" else cues[p]) == k
            ),
            labels=Counter(k for _, k in probes),
            predictions=[cues[i] for i in pred],
        )
        x, y = zip(*(sequence(rng, 64) for _ in range(512)))
        exact = model(F.one_hot(torch.tensor(x), len(cues)).float())[0].argmax(-1) == torch.tensor(y)
        report["timing"] = dict(
            total=exact.numel(), correct=int(exact.sum()), streams=int(exact.all(-1).sum())
        )
    print(report["timing"], report["heldout"]["correct"])
    (ROOT / "results" / ("train_" + name + ".json")).write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf8"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--wide", action="store_true")
    parser.add_argument("--detailed", action="store_true")
    train(**vars(parser.parse_args()))

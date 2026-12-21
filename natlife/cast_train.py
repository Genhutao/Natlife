"""Transfer a stage reader to natural Chinese dialogue and first-/second-person reference."""

import argparse
import json
import re
import time
from collections import Counter
from random import Random

import torch
from torch.nn import functional as F

from . import theatre_data as data
from .cast_practice import EXTRA_CUES, draw, name
from .concept_train import ROOT
from .continual import digest
from .dialogue_state import MAX_NAME
from .scene_utterances import PROMPTS
from .theatre_model import DIRECTIONS, SceneEncoder
from .theatre_train import line
from .theatre_variation import token
from .timeline import batch_text, symbols


def normalize(x):
    return re.sub(r"[^\w#@]", "", x).lower()


def exercises():
    exact = {normalize(x) for t in data._TURNS.values() for x in t.heldout}
    return {
        k: tuple(row for row in examples if normalize(row) not in exact)
        for k, examples in PROMPTS.items()
    }


def sample(rng, materials):
    prob = rng.random()
    if prob < 0.29:
        return draw(rng)
    if prob < 0.65:
        return line(rng, True)
    cue = rng.choice(data.SCENES)
    p = rng.choice(materials[cue])
    make = name if data._TURNS[cue].pool == "person" else token
    word = make(rng) if "#" in p else ""
    other = make(rng)
    while other == word:
        other = make(rng)
    p = p.replace("#", word).replace("@", other)
    if rng.random() < 0.42:
        p = (
            rng.choice(
                (
                    "主人，",
                    "等下，",
                    "亲爱的，",
                    "我说，",
                    "哎嘿，",
                    "朋友，",
                    "小猫咪，",
                    "骑士啊，",
                    "大魔王，",
                    "你听，",
                    "那",
                    "还没说完呢，",
                    "不过",
                    "别紧张，",
                    "好。",
                    "今天",
                    "现在啊，",
                    "行了，",
                    "对了，",
                    "谢谢，",
                    "说回来，",
                    "跟你说个事，",
                    "请问，",
                    "咦？",
                    "勇士，",
                    "大人，",
                    "老师，",
                    "还有件事，",
                    "忽然想到，",
                    "再问一遍，",
                )
            )
            + p
        )
    if rng.random() < 0.5:
        p = p.rstrip("。！？，") + rng.choice(
            (
                "",
                "喵",
                "呢",
                "哦",
                "呀！",
                "，你觉得呢",
                "，记住了吧",
                "，可以吗",
                "嘛",
                "，好不好",
                "啊",
                "…",
                "对吧",
                "？",
                "嗯？",
                "行吗",
                "吧",
                "，我有点急",
                "喵～",
            )
        )
    if rng.random() < 0.17:
        p = re.sub(r"[。！、？，]", "", p)
    return p, cue, word


def train(steps=7200, threads=3, props=False, recipient=False):
    if recipient:
        props = True
        from .stage_lessons import event
    seed = 180713
    torch.set_num_threads(threads)
    torch.manual_seed(seed)
    rng = Random(seed)
    checkpoint = "n1_props" if props else "n1_cast"
    extra = EXTRA_CUES
    if props:
        from .prop_curriculum import ALIAS, vary

        extra = (*extra, *ALIAS)
    parent = ROOT / "adapters" / ("n1_cast.pt" if props else "n1_perform.pt")
    if recipient:
        checkpoint = "n1_recipient"
        parent = ROOT / "adapters/n1_props.pt"
    base = torch.load(parent, map_location="cpu", weights_only=True)
    assert base["scenes"] == data.SCENES
    encoder = SceneEncoder((*data.SCENES, *extra))
    current = encoder.state_dict()
    with torch.no_grad():
        for key, v in base["model"].items():
            if v.shape == current[key].shape:
                current[key].copy_(v)
            elif key.startswith("label."):
                current[key][: len(v)].copy_(v)
            else:
                raise ValueError(key)
    opt = torch.optim.AdamW(
        encoder.parameters(),
        lr=0.00026 if recipient else 0.00038 if props else 0.00048,
        weight_decay=0.012,
    )
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, 0.000055)
    materials = exercises()
    report = dict(
        seed=seed,
        parent=digest(parent),
        steps=steps,
        sources={
            f: digest(ROOT / f)
            for f in (
                "scene_utterances.py",
                "theatre_data.py",
                "cast_practice.py",
                "theatre_variation.py",
            )
        },
        added_phrases=sum(map(len, materials.values())),
        parameters=sum(p.numel() for p in encoder.parameters()),
        log=[],
    )
    if props:
        report["sources"]["prop_curriculum.py"] = digest(ROOT / "prop_curriculum.py")
    if recipient:
        for course in ("stage_lessons", "exchange_lessons", "everyday_lessons", "felt_lessons"):
            report["sources"][course + ".py"] = digest(ROOT / (course + ".py"))
    records = Counter()
    start = time.monotonic()
    for i in range(1, steps + 1):
        rows = [
            event(rng)
            if recipient and rng.random() < 0.42
            else vary(rng, materials)
            if props and rng.random() < 0.42
            else sample(rng, materials)
            for j in range(40)
        ]
        ids, lengths = batch_text([x[0] for x in rows])
        if lengths.max() > 96:
            raise ValueError(rows[int(lengths.argmax())])
        tags = torch.zeros_like(ids, dtype=torch.float)
        for j, (text, cue, word) in enumerate(rows):
            records[cue] += 1
            if word:
                pos = 1 + len(list(symbols(text[: text.rindex(word)])))
                size = len(list(symbols(word)))
                if size > MAX_NAME:
                    raise ValueError(word)
                tags[j, pos : pos + size] = 1.0
        kinds = torch.tensor([encoder.kinds.index(row[1]) for row in rows])
        # Keep a clean half of every batch. Retain word boundaries for masked symbols.
        erase = (torch.rand(ids.shape) < 0.11) & (ids >= 8) & (torch.rand((len(rows), 1)) < 0.5)
        if props:
            erase &= tags == 0
        ids.masked_fill_(erase, 3)
        mask = ids >= 8
        logits, span, aux = encoder(ids, lengths)
        ce = F.cross_entropy(logits, kinds, label_smoothing=0.045)
        loss = (
            ce
            + 0.95
            * F.binary_cross_entropy_with_logits(span[mask], tags[mask], pos_weight=tags.new_tensor(3.2))
            + 0.003 * aux
        )
        if props:
            # Train the MAP interval used at inference, including both endpoints.
            present = tags.sum(1) > 0
            if present.any():
                windows = F.pad(span, (0, MAX_NAME - 1)).unfold(1, MAX_NAME, 1)
                scores = windows.cumsum(-1).flatten(1)
                expected = tags.argmax(1) * MAX_NAME + tags.sum(1).long() - 1
                loss = loss + 0.22 * F.cross_entropy(scores[present], expected[present])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(encoder.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        schedule.step()
        if i == 1 or i % 320 == 0 or i == steps:
            row = dict(
                step=i,
                seconds=round(time.monotonic() - start, 1),
                loss=round(float(loss.detach()), 4),
                intent=int((logits.argmax(1) == kinds).sum()),
                span=int((((span > 0) == tags.bool()) | ~mask).all(1).sum()),
            )
            print(row, flush=True)
            report["log"].append(row)
    path = ROOT / "adapters" / (checkpoint + ".pt")
    tmp = path.with_suffix(".part")
    torch.save(
        dict(scenes=data.SCENES, extra=extra, directions=DIRECTIONS, model=encoder.state_dict()),
        tmp,
    )
    tmp.replace(path)
    report.update(sha256=digest(path), examples=records)
    (ROOT / "results" / ("train_" + checkpoint + ".json")).write_text(
        json.dumps(report, indent=2), encoding="utf8"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=int, default=7200)
    p.add_argument("--threads", type=int, default=3)
    p.add_argument("--props", action="store_true")
    p.add_argument("--recipient", action="store_true")
    train(**vars(p.parse_args()))

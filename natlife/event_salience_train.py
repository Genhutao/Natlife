"""Offline event selection training. Only generated text and source supervision are used."""

import argparse
from collections import Counter
import random

import torch
from torch.nn import functional as F

from .event_salience import CHECKPOINT, FORMAT, MEMORY, EventNet, _chunks, _links, _pack, _text
from .synthetic_long import build


TRAIN_SEED = 781043
BATCH = 32

# Training augmentation only. Substitutions never run on inference text.
AUGMENT = (
    ("放进", "搁进"), ("我把", "我将"), ("以后", "往后"), ("套进", "装进"),
    ("一开始", "起初"), ("最后", "最终"), ("最先", "最早"), ("最初", "一开始"),
    ("地点", "位置"), ("核对", "查清"), ("确认", "核实"), ("更正", "纠正"),
    ("实际", "事实上"), ("真的", "实际"), ("到底", "究竟"), ("现在", "眼下"),
    ("彻底", "完全"), ("保管", "看管"), ("看管", "照看"), ("收进", "装入"),
    ("归还", "还回"), ("借出去", "借出"), ("借到", "借来"), ("始终", "一直"),
    ("以为", "认定"), ("觉得", "认为"), ("相信", "以为"), ("转述", "转告"),
    ("假如", "如果"), ("下雨", "降雨"), ("计划", "安排"), ("寄放", "存放"),
    ("明天", "明日"), ("执行", "实施"), ("搬到", "移到"), ("搬动", "移动"),
    ("原本", "起初"), ("作废", "撤销"), ("笔误", "写错"), ("挪动", "移动"),
    ("应该", "该"), ("哪儿", "哪里"), ("什么地方", "哪儿"), ("是谁", "是哪位"),
)


def _variation(s, rng):
    if rng.random() < 0.4:
        return s
    for old, new in AUGMENT:
        if old in s and rng.random() < 0.6:
            s = s.replace(old, new)
    return s


def _example(serial, rng, *, seed=TRAIN_SEED, vary=_variation):
    scene = build(serial, seed, include_noise=True)
    noise = set(scene["noise"])
    asked = list(scene["questions"])
    # Never feed the generator's other fields or an answer string into the net.
    rows = [(s, i) for i, s in enumerate(scene["lines"]) if s not in noise]
    if rng.random() < 0.65:
        # Competing stories make a good event a negative example for another query.
        # Avoid two equally valid stories if a question has no identifying object.
        anchored = scene["kind"] in ("revision", "route", "counterfactual")
        other_id = serial if anchored and rng.random() < 0.8 else serial + rng.randrange(1, 5) * 5
        other = build(other_id, seed + 1, include_noise=True)
        distractors = set(other["noise"])
        rows.extend((s, None) for s in other["lines"] if s not in distractors)
    rows.extend((s, None) for s in rng.sample(scene["noise"], min(len(noise), MEMORY - len(rows))))
    rows.extend([("", None)] * (MEMORY - len(rows)))
    # Randomizing event and question order rules out learning either as a target index.
    rng.shuffle(rows)
    if rng.random() < 0.25:
        rng.shuffle(asked)
    lines = [vary(s, rng) for s, _ in rows]
    qs = [vary(q["q"], rng) for q in asked]
    targets = [[idx in q["sources"] for _, idx in rows] for q in asked]
    # Admission also keeps competing stories, even though only one is being asked about.
    admission = [idx is not None or (s and s not in noise) for s, idx in rows]
    return lines, qs, targets, list(map(bool, admission))


def _frequency(examples):
    counts = Counter()
    total = 0
    for lines, *_ in examples:
        for s in lines:
            if s:
                total += 1
                for n in (2, 3, 4):
                    counts.update(_chunks(_text(s), n))
    # Only frequent n-grams need a stored discount. No scenes or answers are saved.
    limit = total * 0.0025
    return {g: limit / c for g, c in sorted(counts.items()) if c > limit}


def _batch(examples, common, features_fn=_links):
    texts, features, gold, keep, valid = [], [], [], [], []
    for lines, qs, targets, admission in examples:
        texts.extend(lines + qs + [" ".join(qs[:i]) for i in range(len(qs))])
        features.append([features_fn(lines, qs[:i+1], common) for i in range(len(qs))])
        gold.append(targets)
        keep.append(admission)
        valid.append(list(map(bool, lines)))
    return (
        _pack(texts), torch.tensor(features), torch.tensor(gold, dtype=torch.float),
        torch.tensor(keep, dtype=torch.float), torch.tensor(valid),
    )


def train(
    *, scenes=2400, epochs=15, seed=9031, path=CHECKPOINT, sample=_example,
    dropout=0.12, positive_weight=4.0, threshold=0.35, features_fn=_links,
    format_version=FORMAT,
):
    if min(scenes, epochs) <= 0:
        raise ValueError("positive scene and epoch counts required")
    torch.set_num_threads(2)
    torch.manual_seed(seed)
    rng = random.Random(seed)
    net = EventNet()
    optimizer = torch.optim.AdamW(net.parameters(), lr=0.006)
    data = [sample(i, rng) for i in range(scenes)]
    rng.shuffle(data)
    common = _frequency(data)
    batches = [_batch(data[i:i+BATCH], common, features_fn) for i in range(0, len(data), BATCH)]
    del data
    print(f"prepared {scenes} scenes, {len(common)} frequency discounts", flush=True)
    for epoch in range(epochs):
        rng.shuffle(batches)
        loss_sum = 0.0
        for encoded, links, gold, keep, valid in batches:
            optimizer.zero_grad(set_to_none=True)
            vectors = F.dropout(net.encode(*encoded), p=dropout).reshape(len(gold), MEMORY + 6, -1)
            events, q, h = vectors.split((MEMORY, 3, 3), dim=1)
            logits = net.scores(events, q, h, links)
            admission = net.admission(events).squeeze(-1)
            mask = valid[:, None].expand_as(logits)
            read_loss = F.binary_cross_entropy_with_logits(
                logits[mask], gold[mask], pos_weight=torch.tensor(positive_weight)
            )
            loss = read_loss + F.binary_cross_entropy_with_logits(admission[valid], keep[valid])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
            optimizer.step()
            loss_sum += loss.item()
        print(f"epoch {epoch+1} loss {loss_sum / len(batches):.5f}", flush=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(dict(format=format_version, weights=net.state_dict(), common=common, threshold=threshold), path)
    print(f"saved {path}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenes", type=int, default=2400)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--seed", type=int, default=9031, help="model and augmentation seed")
    torch.set_num_interop_threads(1)
    train(**vars(parser.parse_args()))

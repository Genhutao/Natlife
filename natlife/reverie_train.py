"""Fit the offline composer and read head. Only the lexicon, not the
grouping or synthetic phrase combinations, ships in the state dictionary."""

import argparse
import json
from pathlib import Path

import torch
from torch.nn import functional as F

from .concept_train import ROOT
from .continual import digest
from .reverie import ARCH, MIN_CONFIDENCE, MOODS, Reverie, encode
from .reverie_examples import IMAGES, challenge, curriculum, expanded


@torch.inference_mode()
def evaluate(net, train, held, seed, positive, negative):
    y = torch.tensor([row for _, row in held])
    style = torch.tensor([m for m, _ in held])
    pred = net.compose(F.pad(y[:, :-1], (1, 0)), style)
    scores = {}
    for name, p in (("causal", pred), ("without_previous", net.compose(torch.zeros_like(y), style))):
        scores[name] = round(float(F.cross_entropy(p.transpose(-1, -2), y)), 5)
    training = set(
        "".join([w for part in net.lexicon for w in part][v - 1] for v in row) for _, row in train
    )
    topics = {}
    for i, (_, *parts) in enumerate(IMAGES):
        for k, part in enumerate(parts):
            for token in part.split("|"):
                topics[k, token] = i
    mood_hits = total_conditioned = linked = unseen = 0
    generated = set()
    for i in range(700):
        m = i % len(MOODS)
        phrase = net.make(MOODS[m], seed=seed + i)
        generated.add(phrase)
        unseen += int(phrase not in training)
        groups = []
        for k, vocab in enumerate(net.lexicon):
            word = next(w for w in vocab if phrase.startswith(w))
            groups.append(topics[k, word])
            phrase = phrase[len(word) :]
        linked += int(len(set(groups)) == 1)
        if m:
            mood_hits += int(IMAGES[groups[0]][0] == MOODS[m])
            total_conditioned += 1
    values = net.request(encode(positive + negative))[:, 0].sigmoid().tolist()
    missed = [t for t, v in zip(positive, values[: len(positive)], strict=True) if v < MIN_CONFIDENCE]
    mistaken = [t for t, v in zip(negative, values[len(positive) :], strict=True) if v >= MIN_CONFIDENCE]
    return dict(
        phrase_nll=scores,
        draws=700,
        distinct=len(generated),
        theme_match=linked,
        untrained_combination=unseen,
        style_matches=mood_hits,
        conditioned=total_conditioned,
        read=dict(
            positive=len(positive), negative=len(negative), missed=missed, false_positive=mistaken
        ),
    )


def train(name, seed, steps):
    if not name.startswith("n1_reverie") or not name.replace("_", "").isalnum():
        raise ValueError(name)
    dest = ROOT / "adapters" / (name + ".pt")
    if dest.exists():
        raise FileExistsError(dest)
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    lex, data, held = curriculum(seed)
    positive, negative = challenge()
    avoid = set(positive + negative)
    samples = [(q, g) for q, g in expanded(seed + 2) if q not in avoid]
    reads = encode([q for q, _ in samples])
    target = torch.tensor([float(g) for _, g in samples])
    # Mark the fictional subfamilies of the authored positive prompts only.
    subgroups = ("联想", "奇思妙想", "幻想", "想象", "胡思乱想", "画面", "遐想", "空想")
    specific = torch.tensor([float(g and any(s in q for s in subgroups)) for q, g in samples])
    y = torch.tensor([ids for _, ids in data])
    x = F.pad(y[:, :-1], (1, 0))
    mood = torch.tensor([m for m, _ in data])
    net = Reverie(lex)
    with torch.no_grad():
        net.letters.weight.mul_(0.13)
    opt = torch.optim.AdamW(net.parameters(), lr=0.004)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, 0.0003)
    for j in range(steps):
        i = torch.randint(len(y), (96,))
        p = net.compose(x[i], mood[i])
        words = F.cross_entropy(p.transpose(1, 2), y[i])
        k = torch.randint(len(target), (80,))
        asks, special = net.request(reads[k]).unbind(-1)
        head = F.binary_cross_entropy_with_logits(asks, target[k])
        head = head + F.binary_cross_entropy_with_logits(special, specific[k], weight=target[k])
        opt.zero_grad()
        (words + head).backward()
        opt.step()
        schedule.step()
        if j % 250 == 0:
            print(j, round(float(words.detach()), 5), round(float(head.detach()), 5), flush=True)
    report = evaluate(net.eval(), data, held, seed + 101, positive, negative)
    torch.save(dict(arch=(ARCH, MOODS), model=net.state_dict(), lexicon=lex), dest)
    result = dict(
        seed=seed,
        steps=steps,
        sha256=digest(dest),
        parameters=sum(p.numel() for p in net.parameters()),
        phrases=len(set(ids for _, ids in data)),
        read_items=len(samples),
        held=len(held),
        source=digest(Path(__file__)),
        curriculum=digest(Path(__file__).with_name("reverie_examples.py")),
        diagnostic=report,
        scope="Fictional recombination on a small authored lexicon. Held-out combinations share words. Read examples are a development diagnostic, not general conversation.",
    )
    (ROOT / "results" / ("train_" + name + ".json")).write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf8"
    )
    print(report, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--name", default="n1_reverie_trace")
    p.add_argument("--seed", type=int, default=219043)
    p.add_argument("--steps", type=int, default=2350)
    train(**vars(p.parse_args()))

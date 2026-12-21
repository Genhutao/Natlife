"""Train on the verified parent stream only. No imports of evaluation tasks or examples."""

import argparse
import json
import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from random import Random

import torch
from torch.nn import functional as F

from .compositional_code import load_contextual
from .concept_train import ROOT
from .construct_model import Construction, bags, graphs
from .construct_structure import EDIT_CLASSES, code_shape, neighborhoods, question_grams
from .continual import digest
from .duplex_review import summary
from .program_model import lex
from .program_provenance import fingerprint, known, structural
from .timeline import batch_text


@dataclass
class Item:
    ids: list
    graph: Counter
    arity: int
    patches: list
    labels: list
    questions: list
    family: str
    shape: str


@torch.no_grad()
def prepare(writer):
    words = {w: i for i, w in enumerate(writer.words)}
    prompts, items = [], {}
    for text, src, family in known("n1_duplex"):
        if src not in items:
            code = code_shape(src)
            if not code.valid or not 1 <= len(code.args) <= 8 or not code.slots:
                raise ValueError("unusable training program " + fingerprint(src))
            ids = [words[w] for w in lex(src)]
            items[src] = Item(ids, code.graph, len(code.args) - 1, neighborhoods(ids, code.slots),
                              [ids[i] for i, _ in code.slots], [],
                              family if family != src else "basic", structural(src))
        items[src].questions.append(len(prompts))
        prompts.append(text)
    contexts = []
    for start in range(0, len(prompts), 24):
        memory = writer.encode(*batch_text(prompts[start:start + 24]))[0]
        contexts.append(summary(memory))
    return list(items.values()), torch.cat(contexts), [question_grams(q) for q in prompts]


def partition(items):
    # Keep all variants of structurally identical code together, including renamed functions.
    train, audit = [], []
    for i, item in enumerate(items):
        (audit if int(item.shape, 16) % 10 == 0 else train).append(i)
    if not audit or {items[i].shape for i in train} & {items[i].shape for i in audit}:
        raise RuntimeError("structural holdout failed")
    return train, audit


def sample(rng, rows, items, context, grams, n=20, count=14):
    # Place nearby programs into the same contrastive batch, including small semantic differences.
    window = min(48, len(rows))
    if rng.random() < 0.7:
        start = rng.randrange(len(rows) - window + 1)
        subset = rng.sample(rows[start:start + window], n)
    else:
        subset = rng.sample(rows, n)
    selected = [items[i] for i in subset]
    qids = [rng.choice(item.questions) for item in selected]
    indices = [rng.choices(range(len(item.patches)), k=count) for item in selected]
    chunks = torch.tensor([[item.patches[i] for i in ids] for item, ids in zip(selected, indices, strict=True)])
    truth = torch.tensor([[item.labels[i] for i in ids] for item, ids in zip(selected, indices, strict=True)])
    arity = torch.tensor([item.arity for item in selected])
    return (context[qids], bags([grams[i] for i in qids]), graphs([item.graph for item in selected]),
            chunks), truth, arity


@torch.inference_mode()
def audit(net, args):
    rng = Random(951001)
    net.eval()
    stats = Counter()
    slots = defaultdict(Counter)
    for _ in range(72):
        batch, truth, arity = sample(rng, *args)
        match, repair, number = net(*batch)
        stats["match"] += int((match.argmax(1) == torch.arange(len(truth))).sum())
        stats["arity"] += int((number.argmax(1) == arity).sum())
        stats["queries"] += len(truth)
        q = net.question(batch[0], batch[1])
        shuffled = net.predict(q.roll(1, 0), batch[-1])
        for i, name in enumerate(EDIT_CLASSES, 1):
            valid = batch[-1][..., -1].eq(i)
            slots[name]["total"] += int(valid.sum())
            slots[name]["correct"] += int((repair.argmax(-1).eq(truth) & valid).sum())
            slots[name]["shuffled_question"] += int((shuffled.argmax(-1).eq(truth) & valid).sum())
    return dict(stats=stats, slots=dict(slots), candidates=20,
                scope="Withheld from the new heads only. The frozen ancestor saw this corpus.")


def train(steps=4800, threads=2):
    if not 1 <= threads <= 2 or steps < 1:
        raise ValueError("threads must be 1 or 2 and steps must be positive")
    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)
    seed = 175023
    rng = Random(seed)
    torch.manual_seed(seed)
    start = time.monotonic()
    path = ROOT / "adapters/n1_duplex.pt"
    parent = json.loads((ROOT / "results/train_n1_duplex.json").read_text(encoding="utf8"))
    if digest(path) != parent["sha256"]:
        raise ValueError("parent digest differs")
    writer = load_contextual(path).writer.eval().requires_grad_(False)
    items, context, grams = prepare(writer)
    train_set, held = partition(items)
    for row in (train_set, held):
        row.sort(key=lambda i: (items[i].family, len(items[i].ids)))
    net = Construction(len(writer.words), writer.writer.hidden_size)
    opt = torch.optim.AdamW(net.parameters(), lr=0.003, weight_decay=0.015, foreach=False)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, 0.00025)
    stats = dict(seed=seed, threads=threads, steps=steps, parent=parent["sha256"], stream=parent["stream"],
                 count=len(items), prompts=len(grams), train_programs=len(train_set), held_programs=len(held),
                 split=fingerprint(json.dumps([[items[i].shape for i in row] for row in (train_set, held)])),
                 parameters=sum(w.numel() for w in net.parameters()), log=[],
                 files={p: digest(ROOT / p) for p in
                        ("construct_train.py", "construct_model.py", "construct_structure.py")})
    print("Prepared", stats["train_programs"], stats["held_programs"], "parameters", stats["parameters"], flush=True)
    for step in range(1, steps + 1):
        batch, truth, arity = sample(rng, train_set, items, context, grams)
        scores, repair, number = net(*batch)
        targets = torch.arange(len(truth))
        lexical = F.cross_entropy(repair.flatten(0, 1), truth.flatten())
        paired = 0.5 * (F.cross_entropy(scores, targets) + F.cross_entropy(scores.T, targets))
        loss = lexical + 0.58 * paired + 0.17 * F.cross_entropy(number, arity)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        if step == 1:
            stats["connected"] = sum(w.numel() for w in net.parameters() if w.grad is not None)
            stats["first_nonzero"] = sum(int(w.grad.count_nonzero()) for w in net.parameters() if w.grad is not None)
            if stats["parameters"] != stats["connected"]:
                raise RuntimeError("disconnected trainable parameters")
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.2, error_if_nonfinite=True)
        opt.step()
        sched.step()
        if step == 1 or step % 300 == 0 or step == steps:
            row = dict(step=step, elapsed=round(time.monotonic() - start, 1), loss=round(float(loss.detach()), 5),
                       pairing=int(scores.argmax(1).eq(targets).sum()), local=int(repair.argmax(-1).eq(truth).sum()))
            stats["log"].append(row)
            print(row, flush=True)
    stats["audit"] = audit(net, (held, items, context, grams))
    stats["elapsed"] = round(time.monotonic() - start, 1)
    dest = ROOT / "adapters/construct_n1.pt"
    tmp = dest.with_suffix(".pending")
    torch.save(dict(model=net.state_dict(), parent=stats["parent"], architecture="construct-v1"), tmp)
    tmp.replace(dest)
    stats["sha256"] = digest(dest)
    report = ROOT / "results/construct_train.json"
    temp = report.with_suffix(".pending")
    temp.write_text(json.dumps(stats, indent=2), encoding="utf8")
    temp.replace(report)
    print(stats["audit"], flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=4800)
    ap.add_argument("--threads", type=int, default=2)
    train(**vars(ap.parse_args()))

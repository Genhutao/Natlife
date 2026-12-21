"""Teach a reader to recognize corrupted code and match clean procedures to their intent."""

import argparse
import ast
import json
import time
from random import Random

import torch
from torch.nn import functional as F

from .compositional_code import load_contextual
from .concept_train import ROOT
from .continual import digest
from .duplex_review import ReverseReader, summary
from .program_model import BOS, EOS, PAD, lex
from .program_provenance import known
from .program_review_train import perturb
from .timeline import batch_text


def paired(rng, part, choices, context, pool, count, vocab):
    window = rng.randrange(len(part))
    rows = rng.sample(part[max(window - 38, 0) : window + 39], count)
    target = []
    code = []
    span = []
    args = []
    for i in rows:
        source, arity = pool[i]
        target.append(rng.choice(choices[i]))
        code.append((BOS, *source, EOS))
        span.append((-1, -1))
        args.append(arity)
    for i in rows:
        sequence, _ = pool[i]
        region = (-1, -1)
        for _ in range(80):
            # Negative examples are corrupted only with material from this partition.
            p, region = perturb(rng, sequence, choices.data, vocab)
            if region[0] >= 0:
                break
        if region[0] < 0:
            raise RuntimeError("no mutation")
        code.append((BOS, *p, EOS))
        span.append(region)
    n = max(map(len, code))
    x = torch.tensor([p + (PAD,) * (n - len(p)) for p in code])
    idx = torch.arange(n)[None, :]
    a, b = torch.tensor(span).unbind(-1)
    return x, context[target], torch.tensor(args), ((idx >= a[:, None]) & (idx < b[:, None])).float()


class Partition(dict):
    def __init__(self, index, queries, data):
        super().__init__((i, queries[i]) for i in index)
        self.data = [data[i] for i in index]


def prepare(writer, rng):
    # This iterator accepts verified training programs only. It does not import held-out questions.
    index = {w: i for i, w in enumerate(writer.words)}
    groups = {}
    for q, p, _ in known("n1_linked"):
        groups.setdefault(p, []).append(q)
    sources = sorted(groups)
    rng.shuffle(sources)
    pool = []
    questions = []
    samples = []
    for src in sources:
        fn = next(n for n in ast.parse(src).body if isinstance(n, ast.FunctionDef) and n.name == "solve")
        pool.append((tuple(index[k] for k in lex(src)), len(fn.args.args) - 1))
        name = groups[src]
        samples.append(list(range(len(questions), len(questions) + len(name))))
        questions.extend(name)
    vectors = []
    with torch.no_grad():
        for i in range(0, len(questions), 24):
            prompts = questions[i : i + 24]
            base = writer.encode(*batch_text(prompts))[0]
            vectors.append(summary(base))
    context = torch.cat(vectors)

    def split(indices):
        part = sorted(indices, key=lambda i: len(pool[i][0]))
        return part, Partition(part, samples, pool)

    return pool, context, split(range(120, len(sources))), split(range(120))


def train(steps=5200, threads=2):
    torch.set_num_threads(threads)
    seed = 416363
    rng = Random(seed)
    torch.manual_seed(seed)
    path = ROOT / "adapters/n1_linked.pt"
    report = json.loads((ROOT / "results/train_n1_linked.json").read_text(encoding="utf8"))
    if digest(path) != report["sha256"]:
        raise ValueError("writer weight mismatch")
    base = load_contextual(path)
    vocab = len(base.words)
    net = ReverseReader(vocab, base.writer.hidden_size)
    pool, context, train_set, held = prepare(base, rng)
    opt = torch.optim.AdamW(net.parameters(), lr=0.0025, weight_decay=0.01)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, 0.00013)
    n = 12
    labels = torch.arange(n)
    clean = torch.cat((torch.ones(n), torch.zeros(n)))
    stats = dict(
        seed=seed,
        torch_threads=threads,
        steps=steps,
        parent=report["sha256"],
        stream=report["stream"],
        source={k: digest(ROOT / k) for k in ("duplex_train.py", "duplex_review.py")},
        width=16,
        count=len(pool),
        reader_train=len(train_set[0]),
        reader_holdout=len(held[0]),
        reader_parameters=sum(p.numel() for p in net.parameters()),
        log=[],
    )
    start = time.monotonic()
    for i in range(1, steps + 1):
        x, z, arity, span = paired(rng, *train_set, context, pool, n, vocab)
        credible, number, damage, agree = net(x, F.dropout(z, 0.08, True))
        keep = x.ne(PAD)
        correspondence = 0.5 * (
            F.cross_entropy(agree[:, :n], labels) + F.cross_entropy(agree[:, :n].T, labels)
        )
        loss = F.binary_cross_entropy_with_logits(credible, clean) + 0.38 * F.cross_entropy(
            number[:n], arity
        )
        loss = (
            loss
            + 0.60
            * F.binary_cross_entropy_with_logits(damage[keep], span[keep], pos_weight=torch.tensor(8.0))
            + 0.76 * correspondence
        )
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        sch.step()
        if i == 1 or i % 250 == 0 or i == steps:
            row = dict(
                step=i,
                elapsed=round(time.monotonic() - start, 1),
                loss=round(float(loss.detach()), 6),
                matching=int((agree[:, :n].argmax(-1) == labels).sum()),
            )
            stats["log"].append(row)
            print(row, flush=True)
    total = detected = linked = arity_ok = 0
    net.eval()
    with torch.inference_mode():
        for _ in range(96):
            x, z, arity, span = paired(rng, *held, context, pool, n, vocab)
            credible, number, _, agree = net(x, z)
            total += n
            detected += int(((credible > 0) == clean.bool()).sum())
            linked += int((agree[:, :n].argmax(-1) == labels).sum())
            arity_ok += int((number[:n].argmax(-1) == arity).sum())
    stats["audit"] = dict(
        clean=total,
        correct_damage=detected,
        total=2 * total,
        matching=linked,
        arity=arity_ok,
        candidates=n,
    )
    ck = base.checkpoint()
    ck.update(architecture="duplex-v1", reader=net.state_dict(), width=stats["width"])
    dest = ROOT / "adapters/n1_duplex.pt"
    tmp = dest.with_suffix(".pending")
    torch.save(ck, tmp)
    tmp.replace(dest)
    stats["sha256"] = digest(dest)
    (ROOT / "results/train_n1_duplex.json").write_text(json.dumps(stats, indent=2), encoding="utf8")
    print(stats["audit"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--threads", type=int, default=2)
    train(**vars(p.parse_args()))

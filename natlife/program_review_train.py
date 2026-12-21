"""Train a discriminator using only positive programs and distorted variants from the curriculum."""

import ast
import json
import time
from random import Random

import torch
from torch.nn import functional as F

from .concept_train import ROOT
from .contest_practice import samples
from .continual import digest
from .program_model import BOS, EOS, PAD, lex
from .program_review import Review
from .program_train import compositional_rows, split


def practice(words):
    raw = set(p for q, p in split()[0])
    raw.update(p for q, p, f in compositional_rows(True, True))
    raw.update(p for q, p, f in samples())
    index = {w: i for i, w in enumerate(words)}
    pool = []
    for p in sorted(raw):
        fn = next(n for n in ast.parse(p).body if isinstance(n, ast.FunctionDef) and n.name == "solve")
        pool.append((tuple(index[w] for w in lex(p)), len(fn.args.args) - 1))
    return tuple(pool)


def perturb(rng, source, pool, vocab):
    if rng.random() < 0.44:
        return source, (-1, -1)
    p = list(source)
    i = rng.randrange(2, len(p))
    j = min(len(p), i + rng.choice((1, 1, 1, 1, 2, 3, 6, 8, 16, 30)))
    other = rng.choice(pool)[0]
    k = rng.randrange(2, len(other))
    choice = rng.randrange(5)
    replacement = [
        [],
        [rng.randrange(4, vocab)],
        p[i:j] * 2,
        list(other[k : k + (j - i)]),
        list(other[k : k + rng.randrange(12)]),
    ][choice]
    new = tuple((p[:i] + replacement + p[j:])[:384])
    if new == source:
        return source, (-1, -1)
    return new, (i + 1, min(i + len(replacement) + 2, len(new) + 2))


def train(steps=4800):
    torch.set_num_threads(2)
    seed = 912321
    rng = Random(seed)
    torch.manual_seed(seed)
    parent = ROOT / "adapters" / "n1_planning.pt"
    base = torch.load(parent, weights_only=True, map_location="cpu")
    words = base["words"]
    pool = practice(words)
    parts = list(pool)
    rng.shuffle(parts)
    held = parts[:100]
    training = parts[100:]
    net = Review(len(words))
    opt = torch.optim.AdamW(net.parameters(), lr=0.002, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, 0.00018)
    start = time.monotonic()
    report = dict(
        parent=digest(parent),
        steps=steps,
        seed=seed,
        train=len(training),
        held=len(held),
        parameters=sum(p.numel() for p in net.parameters()),
        log=[],
    )

    def batch(rng, data, n):
        programs = []
        labels = []
        arities = []
        targets = []
        for source, arity in rng.choices(data, k=n):
            seq, (i, j) = perturb(rng, source, data, len(words))
            programs.append((BOS, *seq, EOS))
            labels.append(float(i < 0))
            arities.append(arity if i < 0 else -1)
            targets.append((i, j))
        w = max(map(len, programs))
        x = torch.tensor([p + (PAD,) * (w - len(p)) for p in programs])
        offsets = torch.arange(w)[None, :]
        l, r = torch.tensor(targets).unbind(-1)
        edited = (offsets >= l[:, None]) & (offsets < r[:, None])
        return x, torch.tensor(labels), edited.float(), torch.tensor(arities)

    for step in range(1, steps + 1):
        x, y, z, a = batch(rng, training, 20)
        confidence, token, arity = net(x)
        full = F.binary_cross_entropy_with_logits(confidence, y)
        mask = x != PAD
        local = F.binary_cross_entropy_with_logits(
            token[mask], z[mask], pos_weight=token.new_tensor(6.0)
        )
        interface = F.cross_entropy(
            arity, a, reduction="none", ignore_index=-1
        ).sum() / y.sum().clamp_min(1)
        loss = full + 0.65 * local + 0.22 * interface
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        scheduler.step()
        if step == 1 or step % 300 == 0 or step == steps:
            row = dict(
                step=step,
                loss=round(float(loss.detach()), 5),
                elapsed=round(time.monotonic() - start, 1),
            )
            report["log"].append(row)
            print(row, flush=True)
    net.eval()
    good = total = right = clean = 0
    with torch.inference_mode():
        for _ in range(64):
            x, y, z, a = batch(rng, held, 32)
            pred, _, arity = net(x)
            good += int(((pred > 0) == y.bool()).sum())
            total += len(x)
            right += int((arity.argmax(-1) == a).sum())
            clean += int(y.sum())
    report["corruption"] = dict(correct=good, total=total, arity=right, clean=clean)
    print(report["corruption"], flush=True)
    path = ROOT / "adapters" / "n1_review.pt"
    torch.save(dict(parent=report["parent"], words=words, model=net.state_dict()), path)
    report["sha256"] = digest(path)
    (ROOT / "results" / "train_n1_review.json").write_text(json.dumps(report, indent=2), encoding="utf8")


if __name__ == "__main__":
    train()

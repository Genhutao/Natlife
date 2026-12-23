"""Matched vocabulary ablation. One reader receives coherent relations.
Its sibling receives the same vectors permuted within equal symbol lengths.
"""

import argparse
import json
from hashlib import sha256
from pathlib import Path
from random import Random

import torch
from torch.nn import functional as F

from .concept_train import ROOT
from .continual import digest
from .lexical_lessons import batch
from .lexical_reader import ALIGNED, PERMUTED, LexicalReader
from .lexical_teacher import TARGETS
from .native_binding import FIELDS, ROLES, SLOTS, SPANS
from .native_binding_lessons import annotated
from .path_binder import PATH_NAME, STEPS
from .reading_replay import norm
from .spoken_fit import load_data
from .timeline import batch_text


def permute(table, keys, seed):
    g = torch.Generator().manual_seed(seed)
    for size in (1, 2, 3):
        selected = torch.nonzero((keys >= 32768 ** (size - 1)) & (keys < 32768**size)).flatten() + 1
        table[selected] = table[selected[torch.randperm(len(selected), generator=g)]]


def train(permuted=False, steps=7000, seed=581693):
    name_out = PERMUTED if permuted else ALIGNED
    r = Random(seed)
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    dst = ROOT / "adapters" / (name_out + ".pt")
    report = ROOT / "results" / ("train_" + name_out + ".json")
    if dst.exists() or report.exists():
        raise FileExistsError(dst)
    parent = ROOT / "adapters" / (PATH_NAME + ".pt")
    source = torch.load(parent, map_location="cpu", weights_only=True)
    seen = set(source["examples"])
    if sha256("".join(sorted(seen)).encode()).hexdigest() != source["meta"]["ledger"]:
        raise ValueError("ledger changed")
    for name, value in source["meta"]["sources"].items():
        if digest(ROOT / name) != value:
            raise ValueError("changed " + name)
    package = torch.load(TARGETS, map_location="cpu", weights_only=True)
    if digest(ROOT / "lexical_teacher.py") != package["meta"]["implementation"]:
        raise ValueError("feature implementation mismatch")
    table = package["targets"].clone()
    if permuted:
        permute(table, package["keys"], seed)
    net = LexicalReader(package["keys"], table)
    res = net.load_state_dict(source["model"], strict=False)
    extra = set(res.missing_keys)
    if res.unexpected_keys or extra != {"lexicon", "features", "lexical.weight"}:
        raise ValueError(res)
    old = [p for k, p in net.named_parameters() if k not in extra]
    new = [p for k, p in net.named_parameters() if k in extra]
    opt = torch.optim.AdamW(
        [dict(params=old, lr=0.00046), dict(params=new, lr=0.0023)], weight_decay=0.007, foreach=False
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=0.00003)
    data = load_data()
    log = []
    exact = many = correct = count = 0
    for step in range(1, steps + 1):
        examples = batch(data, r, step, seed)
        texts, y = zip(*(annotated(row) for row, _ in examples), strict=True)
        seen.update(sha256(norm(t).encode()).hexdigest() for t in texts)
        gold = torch.tensor(y)
        future = torch.tensor(
            [[FIELDS.index(f) for f in path] + [0] * (STEPS - len(path)) for _, path in examples]
        )
        ids = batch_text(texts)[0]
        if ids.size(1) > 96:
            raise ValueError("context")
        ids.masked_fill_((torch.rand(ids.shape) < 0.026) & (ids >= 8), 3)
        mode, fields, span, path = net(ids)
        loss = F.cross_entropy(mode, gold[:, 0]) + F.cross_entropy(
            fields.flatten(0, 1), gold[:, 1:3].flatten()
        )
        local = F.cross_entropy(span.flatten(0, 1), gold[:, 3:].flatten(), reduction="none")
        weight = 1 + gold[:, 3:].flatten().ne(0).float() * 2
        loss += 3.3 * (weight * local).sum() / weight.sum()
        loss += 1.5 * F.cross_entropy(path.flatten(0, 1), future.flatten())
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1, error_if_nonfinite=True)
        opt.step()
        sched.step()
        with torch.no_grad():
            guess = torch.cat((mode.argmax(1)[:, None], fields.argmax(2), span.argmax(2)), dim=1)
            ok = (guess == gold).all(1) & path.argmax(-1).eq(future).all(1)
            exact += int(ok.sum())
            count += len(ok)
            many += int(future[:, 0].ne(0).sum())
            correct += int((ok & future[:, 0].ne(0)).sum())
        if step % 200 == 0 or step == steps:
            log.append(
                dict(
                    step=step,
                    n=count,
                    exact=exact,
                    compound=many,
                    compound_exact=correct,
                    loss=round(loss.item(), 6),
                )
            )
            print(log[-1], flush=True)
            exact = many = correct = count = 0
    info = dict(
        name=name_out,
        teacher=package["meta"],
        features=digest(TARGETS),
        permuted=permuted,
        seed=seed,
        steps=steps,
        seen=len(seen),
        ledger=sha256("".join(sorted(seen)).encode()).hexdigest(),
        trainable=sum(p.numel() for p in net.parameters()),
        new=sum(p.numel() for p in new),
        parent=digest(parent),
        log=log,
        sources={
            **source["meta"]["sources"],
            **{
                f: digest(ROOT / f)
                for f in ("lexical_teacher.py", "lexical_reader.py", "lexical_lessons.py")
            },
            Path(__file__).name: digest(Path(__file__)),
        },
    )
    with dst.open("xb") as f:
        torch.save(
            dict(
                meta=info,
                model=net.state_dict(),
                examples=sorted(seen),
                layout=(ROLES, FIELDS, SLOTS, SPANS, STEPS, 6),
            ),
            f,
        )
    report.write_text(json.dumps(dict(info, sha256=digest(dst)), indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--permuted", action="store_true")
    train(**vars(parser.parse_args()))

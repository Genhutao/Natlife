"""Re-run a fixed training batch to audit gradient connectivity and test intervention sensitivity."""

import argparse
import json
from collections import defaultdict
from contextlib import contextmanager

import torch

from .compositional_code import load_contextual
from .concept_train import ROOT
from .continual import digest
from .plan_program import blueprint
from .program_model import BOS, EOS, lex
from .timeline import batch_text


@contextmanager
def drop_relations(model):
    # Same parameters and inputs. Only bypass the learned relational correction.
    from .plan_program import PlanningProgram

    model.planning = PlanningProgram.planning.__get__(model)
    try:
        yield
    finally:
        del model.planning


def measure(model, samples):
    ids, lengths = batch_text([q for q, p in samples])
    idx = {word: i for i, word in enumerate(model.words)}
    seq = torch.nn.utils.rnn.pad_sequence(
        [torch.tensor([BOS, *(idx[w] for w in lex(p)), EOS]) for q, p in samples], batch_first=True
    )
    plans = torch.tensor([blueprint(p, model.words) for q, p in samples])
    model.train()
    model.zero_grad(set_to_none=True)
    torch.manual_seed(679334)
    loss, *_ = model.lesson(ids, lengths, seq, plans, torch.zeros_like(seq[:, 1:]))
    loss.backward()
    counts = defaultdict(lambda: dict(trainable=0, connected=0, nonzero=0))
    for key, p in model.named_parameters():
        if not p.requires_grad:
            continue
        row = counts[key.split(".")[0]]
        row["trainable"] += p.numel()
        if p.grad is not None:
            if not torch.isfinite(p.grad).all():
                raise ValueError("nonfinite gradient")
            row["connected"] += p.numel()
            row["nonzero"] += int(p.grad.count_nonzero())
    totals = {k: sum(v[k] for v in counts.values()) for k in ("trainable", "connected", "nonzero")}
    model.eval()
    with torch.inference_mode():
        z = model.encode(ids, lengths)[0]
        a = model.write_tokens(z, seq[:, :-1])[0]
        with drop_relations(model):
            b = model.write_tokens(model.encode(ids, lengths)[0], seq[:, :-1])[0]
        diff = (a - b).abs()
        changed = (a.argmax(-1) != b.argmax(-1)) & (seq[:, 1:] != 0)
    return dict(
        totals=totals,
        modules=counts,
        intervention=dict(
            logit_delta=float(diff.max()),
            tokens=int((seq[:, 1:] != 0).sum()),
            changed=int(changed.sum()),
        ),
    )


def run(name):
    from .variety_corpus import prepare

    torch.set_num_threads(1)
    path = ROOT / f"adapters/{name}.pt"
    report = json.loads((ROOT / f"results/train_{name}.json").read_text(encoding="utf8"))
    if digest(path) != report["sha256"]:
        raise ValueError("wrong checkpoint")
    samples = [(q, p) for q, p, _ in prepare(linked=True)[-1][:6]]
    stats = measure(load_contextual(path), samples)
    stats.update(sha256=report["sha256"], items=len(samples), seed=679334)
    (ROOT / f"results/connectivity_{name}.json").write_text(json.dumps(stats, indent=2), encoding="utf8")
    print(name, stats["totals"], stats["intervention"])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("name", choices=("n1_phases", "n1_variety", "n1_linked"))
    run(**vars(p.parse_args()))

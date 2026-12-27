"""Train and audit composable gestures, prop speech and factual explanations."""

import argparse
import json
from collections import Counter
from hashlib import sha256
from time import monotonic

import torch
from torch.nn import functional as F

from .concept_train import ROOT
from .continual import digest
from .grounded_voice import KINDS, NAME, SCHEMA, SLOTS, Voice
from .grounded_voice_course import course


def fit(tag, seed, steps):
    if not tag.isalnum() or steps < 80:
        raise ValueError("invalid options")
    name = NAME + "_" + tag
    path = ROOT / "adapters" / (name + ".pt")
    report = ROOT / "results" / ("train_" + name + ".json")
    if path.exists() or report.exists():
        raise FileExistsError(name)
    sources = {f: digest(ROOT / f) for f in
               ("grounded_voice.py", "grounded_voice_course.py", "grounded_voice_fit.py")}
    rows = list(course())
    if len(dict(rows)) != len(rows):
        raise ValueError("duplicate control")
    for (i, *_), phrase in rows:
        if Counter(k for k in phrase if k in "CXVS") != Counter(SLOTS[KINDS[i]]):
            raise ValueError(phrase)
    torch.manual_seed(seed)
    conditions = torch.tensor([key for key, text in rows])
    targets = [text for key, text in rows]
    alphabet = "\0" + "".join(sorted(set("".join(targets))))
    width = max(map(len, targets)) + 1
    truth = torch.full((len(targets), width), -100)
    prior = torch.zeros_like(truth)
    prior[:, 0] = len(alphabet)
    for i, s in enumerate(targets):
        codes = torch.tensor([alphabet.index(c) for c in s])
        truth[i, :len(s)], truth[i, len(s)] = codes, 0
        prior[i, 1:len(s)+1] = codes
    net = Voice(alphabet, width)
    optimizer = torch.optim.AdamW(net.parameters(), lr=0.005, weight_decay=0.003)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps, eta_min=0.00025)
    start, history = monotonic(), []
    for step in range(1, steps + 1):
        sample = torch.randperm(len(rows))[:96]
        opt_logits = net(conditions[sample], prior[sample])
        loss = F.cross_entropy(opt_logits.transpose(1, 2), truth[sample])
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        schedule.step()
        if step == 1 or step % 100 == 0 or step == steps:
            decoded = net.generate(conditions)
            passed = sum(x == y for x, y in zip(decoded, targets, strict=True))
            history.append(dict(step=step, passed=passed, loss=round(float(loss.detach()), 6),
                                seconds=round(monotonic() - start, 2)))
            print(name, history[-1], flush=True)
            if passed == len(rows) and float(loss.detach()) < 0.003:
                break
    if passed != len(rows):
        raise RuntimeError("incomplete copy programs")
    if any(digest(ROOT / f) != ref for f, ref in sources.items()):
        raise ValueError("course changed")
    h = sha256(json.dumps(rows, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
    with path.open("xb") as f:
        torch.save(dict(schema=SCHEMA, model=net.state_dict(), alphabet=alphabet, width=width,
                        row_sha256=h), f)
    result = dict(
        checkpoint=path.name, sha256=digest(path), sources=sources, row_sha256=h,
        parameters=sum(p.numel() for p in net.parameters()), steps=step, requested_steps=steps,
        seed=seed, history=history, controls=len(rows), distinct_clauses=len(set(targets)),
        scope="Exact training-clause reconstruction. No prompts, objects, memories or factual labels are inputs to this decoder.",
    )
    with report.open("x", encoding="utf8") as f:
        json.dump(result, f, indent=2)
        f.write("\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("tag")
    parser.add_argument("--seed", type=int, default=188112)
    parser.add_argument("--steps", type=int, default=2500)
    torch.set_num_threads(1)
    fit(**vars(parser.parse_args()))

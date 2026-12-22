"""Fit the N1 floor language encoder against two fixed recurrent contexts."""

import argparse
import json
import time
from collections import Counter
from pathlib import Path
from random import Random

import torch
from torch.nn import functional as F

from . import resumption_contrast as curriculum
from .concept_train import ROOT
from .continual import digest
from .timeline import batch_text
from .turntaking import load_floor

PARENT = "n1_resumption"
NAME = "n1_resumption_contrast"


def checkpoint(name):
    if name != NAME and not (name.startswith(NAME + "_") and name.replace("_", "").isalnum()):
        raise ValueError("select an independent contrast run")
    return ROOT / "adapters" / (name + ".pt")


def contexts(net):
    # Identical input can defer during an explicit hold and pass after a listening request.
    one = torch.eye(len(net.cues))
    states = []
    for prefix in (("hold", "ordinary"), ("hear",)):
        _, state = net(one[[net.cues.index(x) for x in prefix]][None])
        states.append(state)
    return torch.cat(states, dim=1)


def timing_targets(net, labels):
    deferred = dict(mute="quiet", hold="quiet", release="resume", interrupt="pass")
    listening = dict(mute="quiet", hold="quiet", hear="listen", limit="single", ack="single")
    return torch.tensor(
        [
            net.actions.index(mapping.get(label, default))
            for mapping, default in ((deferred, "defer"), (listening, "pass"))
            for label in labels
        ]
    )


def train(name=NAME, steps=1100, seed=913879, scope=False):
    generator = curriculum
    if scope:
        from . import resumption_contrast_scope as generator
    if steps < 1:
        raise ValueError("positive step count required")
    dest = checkpoint(name)
    result = ROOT / "results" / ("resumption_contrast_train_" + name + ".json")
    if dest.exists() or result.exists():
        raise FileExistsError("choose a new run name")
    torch.set_num_threads(2)
    torch.manual_seed(seed)
    rng = Random(seed)
    net = load_floor(PARENT)
    net.gru.requires_grad_(False)
    net.choose.requires_grad_(False)
    net.encoder.train()
    fixed = contexts(net)
    params = [p for p in net.encoder.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=0.000109)
    decay = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=0.000014)
    report = dict(
        name=name,
        parent=PARENT,
        steps=steps,
        seed=seed,
        threads=torch.get_num_threads(),
        parent_hash=digest(ROOT / "adapters" / (PARENT + ".pt")),
        scope=scope,
        generator=digest(Path(curriculum.__file__)),
        recipe=digest(Path(generator.__file__)),
        train=digest(Path(__file__)),
        parameters=sum(p.numel() for p in params),
        counts=Counter(),
        log=[],
    )
    start = time.monotonic()
    for i in range(1, steps + 1):
        texts, labels = zip(*generator.batch(rng))
        report["counts"].update(labels)
        ids, ln = batch_text(texts)
        ids.masked_fill_((ids >= 8) & (torch.rand(ids.shape) < 0.018), 3)
        scores, _, aux = net.encoder(ids, ln)
        target = torch.tensor([net.cues.index(k) for k in labels])
        ce = F.cross_entropy(scores, target, label_smoothing=0.012)
        probs = F.pad(scores.softmax(-1), (0, 1))
        actions, _ = net(probs.repeat(2, 1)[:, None], fixed.repeat_interleave(len(texts), dim=1))
        timing = F.cross_entropy(actions[:, 0], timing_targets(net, labels))
        loss = ce + 0.13 * timing + 0.003 * aux
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1, error_if_nonfinite=True)
        opt.step()
        decay.step()
        if i in (1, steps) or i % 100 == 0:
            stat = dict(
                step=i,
                elapsed=round(time.monotonic() - start, 1),
                ce=round(ce.item(), 6),
                timing=round(timing.item(), 6),
            )
            print(stat, flush=True)
            report["log"].append(stat)
    tmp = dest.with_suffix(".pending")
    with tmp.open("xb") as stream:
        torch.save(dict(cues=net.cues, actions=net.actions, model=net.state_dict()), stream)
    tmp.rename(dest)
    report["sha256"] = digest(dest)
    with result.open("x", encoding="utf8") as stream:
        stream.write(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--name", default=NAME)
    cli.add_argument("--steps", type=int, default=1100)
    cli.add_argument("--seed", type=int, default=913879)
    cli.add_argument("--scope", action="store_true")
    train(**vars(cli.parse_args()))

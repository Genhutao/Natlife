"""Lexical induction and contiguous mention supervision for unfamiliar entities."""

import argparse
import json
import time
from random import Random

import torch
from torch.nn import functional as F

from .concept_train import ROOT
from .continual import digest
from .growth_language import LABELS, WIDTH, GrowthEncoder
from .growth_lessons import sample
from .neural_dialogue import restore
from .timeline import batch_text, symbols


def train(steps=21800, resume=False):
    seed = 165301
    torch.set_num_threads(2)
    torch.manual_seed(seed)
    rng = Random(seed)
    net = GrowthEncoder()
    p = restore("n1_felt")
    state = net.state_dict()
    info = net.load_state_dict(
        {
            k: v
            for k, v in p["model"].items()
            if k in state and state[k].shape == v.shape and not k.startswith("label.")
        },
        strict=False,
    )
    head = [p for k, p in net.named_parameters() if k in info.missing_keys and p.requires_grad]
    prior = [p for k, p in net.named_parameters() if k not in info.missing_keys and p.requires_grad]
    opt = torch.optim.AdamW(
        [dict(params=head, lr=0.0012), dict(params=prior, lr=0.0005)], weight_decay=0.008
    )
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=0.000045)
    stats = dict(
        steps=steps,
        batch=32,
        seed=seed,
        parent=digest(ROOT / "adapters/n1_felt.pt"),
        training=digest(ROOT / "growth_lessons.py"),
        parameters=sum(p.numel() for p in net.parameters()),
        log=[],
    )
    path = ROOT / "adapters/n1_growth.pt"
    tmp = path.with_suffix(".pending")
    snap = path.with_suffix(".resume")
    start = time.monotonic()
    first = 1
    if resume:
        s = torch.load(snap, weights_only=True, map_location="cpu")
        if any(s["report"][k] != v for k, v in stats.items() if k != "log"):
            raise ValueError("training has changed")
        stats = s["report"]
        net.load_state_dict(s["model"])
        opt.load_state_dict(s["opt"])
        sch.load_state_dict(s["sch"])
        rng.setstate(s["rng"])
        torch.set_rng_state(s["random"])
        start -= stats["log"][-1]["elapsed"]
        first = stats["log"][-1]["step"] + 1
    for i in range(first, steps + 1):
        rows = [sample(rng) for _ in range(32)]
        ids, lens = batch_text([r[0] for r in rows])
        gold = torch.tensor([LABELS.index(r[1]) for r in rows])
        flags = torch.tensor([r[3] for r in rows]).float()
        spans = torch.zeros(*ids.shape, 2)
        for j, (text, _, bounds, _) in enumerate(rows):
            for k, span in enumerate(bounds):
                if span:
                    a, b = span
                    left = 1 + len(list(symbols(text[:a])))
                    size = len(list(symbols(text[a:b])))
                    if size > WIDTH:
                        raise ValueError(text)
                    spans[j, left : left + size, k] = 1
        # Unseen pseudo-words, retaining boundaries and within-batch symbol identity.
        selected = (spans.sum(-1) > 0) & (torch.rand(ids.shape) < 0.20)
        ids = torch.where(selected, torch.randint(264, 21256, ids.shape), ids)
        ids.masked_fill_((ids >= 8) & (spans.sum(-1) == 0) & (torch.rand(ids.shape) < 0.018), 3)
        label, loc, heat, aux = net(ids, lens)
        mask = ids >= 8
        obj = (
            F.cross_entropy(label, gold, label_smoothing=0.02)
            + 0.003 * aux
            + 0.26 * F.binary_cross_entropy_with_logits(heat, flags)
        )
        obj = obj + 0.72 * F.binary_cross_entropy_with_logits(
            loc[mask], spans[mask], pos_weight=loc.new_tensor(3.3)
        )
        for component, teacher in zip(loc.unbind(-1), spans.unbind(-1), strict=True):
            ok = teacher.sum(-1) > 0
            if ok.any():
                candidates = F.pad(component, (0, WIDTH - 1)).unfold(1, WIDTH, 1).cumsum(-1).flatten(1)
                where = teacher.argmax(-1) * WIDTH + teacher.sum(-1).long() - 1
                obj = obj + 0.20 * F.cross_entropy(candidates[ok], where[ok])
        opt.zero_grad(set_to_none=True)
        obj.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.4, error_if_nonfinite=True)
        opt.step()
        sch.step()
        if i % 400 == 0 or i in (1, steps):
            match = ((loc > 0) == spans.bool()).flatten(1).all(1)
            row = dict(
                step=i,
                elapsed=round(time.monotonic() - start, 1),
                loss=round(float(obj.detach()), 5),
                labels=int((label.argmax(-1) == gold).sum()),
                spans=int(match.sum()),
            )
            stats["log"].append(row)
            print(row, flush=True)
            torch.save(
                dict(
                    report=stats,
                    model=net.state_dict(),
                    opt=opt.state_dict(),
                    sch=sch.state_dict(),
                    random=torch.get_rng_state(),
                    rng=rng.getstate(),
                ),
                tmp,
            )
            tmp.replace(snap)
    torch.save(dict(labels=LABELS, model=net.state_dict()), tmp)
    tmp.replace(path)
    stats["sha256"] = digest(path)
    (ROOT / "results/train_n1_growth.json").write_text(json.dumps(stats, indent=2), encoding="utf8")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--resume", action="store_true")
    train(**vars(p.parse_args()))

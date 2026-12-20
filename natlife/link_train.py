"""Train cue extraction with arbitrary unseen character spans and distractor questions."""

import argparse
import json
import random
import time

import torch
from torch.nn import functional as F

from .concept_train import ROOT
from .continual import digest
from .link_data import example
from .link_model import LinkEncoder
from .timeline import batch_text
from .timeline_train import targets


def train(steps=3900, resume=False, extend=False, grounded=False, social=False, refine=False):
    if extend:
        steps = 1800
    if grounded:
        steps = 3300
    if social:
        steps = 3400
    if refine:
        steps = 3000
    torch.manual_seed(3905)
    rng = random.Random(3905)
    torch.set_num_threads(3)
    model = LinkEncoder(8 if social or refine else 6 if grounded else 4)
    parent = ROOT / "adapters" / "n1_contrast.pt"
    before = torch.load(parent, map_location="cpu", weights_only=True)["model"]
    missing, extra = model.load_state_dict(before, strict=False)
    if any(not name.startswith(("kind.", "endpoint.")) for name in missing) or any(
        not name.startswith(("time_head.", "quality.")) for name in extra
    ):
        raise ValueError("incompatible parent")
    generator = example
    if extend:
        from .link_variation import contrast

        generator = contrast
        parent = ROOT / "adapters" / "n1_link.pt"
        model.load_state_dict(torch.load(parent, map_location="cpu", weights_only=True)["model"])
    if grounded or social:
        if social:
            from .link_dialogue_data import sample as generator
        else:
            from .link_grounding import grounded as generator
        parent = ROOT / "adapters" / ("n1_calendar_route.pt" if social else "n1_bridge.pt")
        warm = torch.load(parent, map_location="cpu", weights_only=True)["model"]
        for k in ("kind.2.weight", "kind.2.bias"):
            enlarged = model.state_dict()[k].clone()
            enlarged[: len(warm[k])] = warm[k]
            warm[k] = enlarged
        model.load_state_dict(warm)
    if refine:
        from .link_refinement import refine as generator

        parent = ROOT / "adapters" / "n1_social_link.pt"
        model.load_state_dict(torch.load(parent, map_location="cpu", weights_only=True)["model"])
    opt = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=0.00046
        if refine
        else 0.00055
        if social
        else 0.00067
        if grounded
        else 0.00055
        if extend
        else 0.0011,
    )
    lr = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, 0.00017)
    path = (
        ROOT
        / "adapters"
        / (
            "n1_focused_link.pt"
            if refine
            else "n1_social_link.pt"
            if social
            else "n1_calendar_route.pt"
            if grounded
            else "n1_bridge.pt"
            if extend
            else "n1_link.pt"
        )
    )
    report = dict(
        steps=steps,
        seed=3905,
        rows=48 * steps,
        parameters=sum(p.numel() for p in model.parameters()),
        trainable=sum(p.numel() for p in model.parameters() if p.requires_grad),
        parent_sha256=digest(parent),
        log=[],
    )
    start = time.perf_counter()
    first = 1
    snapshot = path.with_suffix(".resume")
    if resume:
        row = torch.load(snapshot, map_location="cpu", weights_only=True)
        if any(row["report"][k] != v for k, v in report.items() if k != "log"):
            raise ValueError("training run changed")
        model.load_state_dict(row["model"])
        opt.load_state_dict(row["opt"])
        lr.load_state_dict(row["lr"])
        rng.setstate(row["random"])
        torch.set_rng_state(row["rng"])
        report = row["report"]
        start -= report["log"][-1]["elapsed"]
        first = report["log"][-1]["step"] + 1
    for step in range(first, steps + 1):
        rows = [generator(rng) for _ in range(48)]
        ids, lengths = batch_text([r.text for r in rows])
        tags = targets(rows, ids.size(1))
        noise = (tags.sum(-1) > 0) & (torch.rand(ids.shape) < 0.44)
        ids = torch.where(noise, torch.randint(264, 21256, ids.shape), ids)
        pred, aux = model(ids, lengths)
        loss = 0.003 * aux
        ok = torch.ones(len(rows), dtype=torch.bool)
        for name in ("kind", "key", "target"):
            gold = torch.tensor([getattr(r, name) for r in rows])
            scores = getattr(pred, name)
            loss = loss + F.cross_entropy(scores, gold, reduction="sum") / (gold >= 0).sum().clamp_min(1)
            ok &= (gold < 0) | (scores.argmax(1) == gold)
        real = ids >= 8
        loss = loss + 3 * F.binary_cross_entropy_with_logits(
            pred.spans[real], tags[real], pos_weight=torch.tensor([6.0, 8.0])
        )
        ok &= ((pred.spans > 0) == tags.bool()).flatten(1).all(1)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        lr.step()
        if step == 1 or step % 200 == 0 or step == steps:
            row = dict(
                step=step,
                loss=round(float(loss.detach()), 5),
                correct=int(ok.sum()),
                elapsed=round(time.perf_counter() - start, 1),
            )
            report["log"].append(row)
            print(row, flush=True)
            if step % 400 == 0 or step == steps:
                tmp = path.with_suffix(".saving")
                torch.save(
                    dict(
                        report=report,
                        model=model.state_dict(),
                        opt=opt.state_dict(),
                        lr=lr.state_dict(),
                        random=rng.getstate(),
                        rng=torch.get_rng_state(),
                    ),
                    tmp,
                )
                tmp.replace(snapshot)
    tmp = path.with_suffix(".pending")
    torch.save(dict(model=model.state_dict(), parent=digest(parent)), tmp)
    tmp.replace(path)
    report["sha256"] = digest(path)
    (ROOT / "results" / ("train_" + path.stem + ".json")).write_text(
        json.dumps(report, indent=2), encoding="utf8"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--extend", action="store_true")
    parser.add_argument("--grounded", action="store_true")
    parser.add_argument("--social", action="store_true")
    parser.add_argument("--refine", action="store_true")
    train(**vars(parser.parse_args()))

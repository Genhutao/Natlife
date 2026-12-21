"""Joint training for retention, sparse episodic addresses and order at variable distances."""

import argparse
import json
import time
from dataclasses import replace
from random import Random

import torch
from torch.nn import functional as F

from .anchor_data import labels, scene
from .anchor_model import AnchorReader
from .concept_train import ROOT
from .continual import digest
from .fact_model import LENGTH, OUTCOMES, Trace, fact_loss
from .fact_train import batch
from .fact_variation import varied
from .reading_data import FILES, reading, revisions
from .timeline import symbols
from .trail_data import task


def exercises(rng, n):
    p = rng.random()
    if p < 0.50:
        same = rng.random() < 0.7
        count = rng.choice([3, 4, 5, 6, 6, 7, 9])
        return [scene(rng, count, same) for _ in range(max(6, n * 5 // count))], True
    elif p < 0.63:
        return [task(rng) for _ in range(n)], False
    elif p < 0.72:
        return [revisions(rng) for _ in range(n)], False
    elif p < 0.85:
        return [varied(rng) for _ in range(n)], False
    return [reading(rng) for _ in range(max(3, n // 3))], False


def objectives(net, rows, detailed, rng, compressed):
    x, q, lag, y, positions, lengths = batch(rows)
    b, t, w = x.shape
    if detailed:
        # A common time offset models long pauses and unrelated intervening messages.
        extra = torch.randint(0, 96, (b, 1))
        lag = lag + extra * (torch.rand(b, 1) < 0.58).long()
    drop = torch.rand(22024) < rng.uniform(0.0, 0.145)
    drop[:264] = False
    drop[21256:] = False
    mapping = torch.where(drop, torch.randint(264, 21256, (22024,)), torch.arange(22024))
    if hasattr(net, "extra_loss"):
        for token in symbols("我你"):
            mapping[token] = token
    x, q = mapping[x], mapping[q]
    q.masked_fill_((torch.rand(q.shape) < 0.022) & (q >= 8), 3)
    written = net.write(x.reshape(b * t, w))
    mem = Trace(*(z.reshape(b, t, *z.shape[1:]) for z in vars(written).values()))
    valid = mem.valid
    if compressed and w > 8:
        top = mem.priority.detach().topk(8, dim=-1).indices
        valid = valid & (torch.zeros_like(valid).scatter_(2, top, True) | (lag[:, :, None] < 6))
    output = net.read(replace(mem, valid=valid), net.write(q), lag)
    # Never let missing copy targets leak through the simulated eviction mask.
    included = valid.flatten(1).gather(1, positions.clamp_min(0))
    remaining = positions.masked_fill(~included, -1)
    sizes = lengths.masked_fill(~included, -1)
    if compressed:
        y = torch.where((~included & (positions >= 0)).any(1), torch.ones_like(y), y)
    read = replace(output, salience=mem.priority.detach()) if detailed else output
    loss = fact_loss(read, y, remaining, sizes)
    extra = loss.new_zeros(())
    if detailed:
        address = torch.zeros_like(output.address)
        salience = torch.zeros_like(mem.priority)
        for i, row in enumerate(rows):
            address[i, list(row.related)] = 1
            for j, a, z in labels(row):
                salience[i, j, a:z] = 1
                salience[i, j, a] = 2
        active = mem.valid.any(2)
        local = F.binary_cross_entropy_with_logits(
            output.address[active], address[active], pos_weight=loss.new_tensor(2.3)
        )
        priority = F.binary_cross_entropy_with_logits(
            mem.priority[mem.valid],
            salience[mem.valid].clamp_max(1),
            weight=1 + salience[mem.valid],
            pos_weight=loss.new_tensor(1.4),
        )
        extra = 0.34 * local + 0.32 * priority
    bridge = torch.zeros_like(mem.priority)
    for i, row in enumerate(rows):
        via = getattr(row, "via", None)
        if via is None:
            continue
        j, l, r = via
        left = 1 + len(list(symbols(row.turns[j][:l])))
        end = left + len(list(symbols(row.turns[j][l:r])))
        bridge[i, j, left:end] = 1
    bridge = F.normalize((bridge * valid).flatten(1), p=1, dim=-1)
    extra = extra + 0.33 * F.cross_entropy(output.bridge, bridge)
    correct = ((output.start.argmax(-1) == positions) | (positions < 0)).all(1)
    if hasattr(net, "extra_loss"):
        extra = extra + net.extra_loss(output, rows)
    return loss + extra, dict(
        count=len(rows),
        positions=int(correct.sum()),
        evicted=int(((~included) & (positions >= 0)).sum()),
    )


def train(steps=27000, threads=2, size=12, resume=False, participants=False):
    seed = 8739347
    rng = Random(seed)
    torch.set_num_threads(threads)
    torch.manual_seed(seed)
    path = ROOT / "adapters/n1_trails.pt"
    old = json.loads((ROOT / "results/train_n1_trails.json").read_text(encoding="utf8"))
    if digest(path) != old["sha256"]:
        raise ValueError("parent not frozen")
    if participants:
        from .fact_exercises import Exercise
        from .participant_lessons import sample as episode
        from .participant_model import FORMS, ParticipantReader

        net = ParticipantReader()
        name = "n1_participant"
    else:
        net = AnchorReader()
        name = "n1_anchor"
    upgraded = net.load_state_dict(
        torch.load(path, map_location="cpu", weights_only=True)["model"], strict=False
    )
    if upgraded.unexpected_keys or not upgraded.missing_keys:
        raise ValueError("no transfer")
    fresh = [p for k, p in net.named_parameters() if k in upgraded.missing_keys]
    inherited = [p for k, p in net.named_parameters() if k not in upgraded.missing_keys]
    opt = torch.optim.AdamW(
        [dict(params=fresh, lr=0.0016), dict(params=inherited, lr=0.00058)], weight_decay=0.009
    )
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=0.000085)
    report = dict(
        steps=steps,
        threads=threads,
        batch=size,
        seed=seed,
        parent=old["sha256"],
        train=FILES["train"],
        parameters=sum(p.numel() for p in net.parameters()),
        fresh=sum(p.numel() for p in fresh),
        data={
            s: digest(ROOT / (s + ".py"))
            for s in ("anchor_data", "anchor_model", "trail_data", "reading_data", "anchor_train")
        },
        log=[],
    )
    if participants:
        report["data"].update(
            {s: digest(ROOT / (s + ".py")) for s in ("participant_lessons", "participant_model")}
        )
    target = ROOT / f"adapters/{name}.pt"
    snap = target.with_suffix(".resume")
    tmp = target.with_suffix(".pending")
    first = 1
    start = time.monotonic()
    if resume:
        saved = torch.load(snap, weights_only=True, map_location="cpu")
        if any(v != saved["report"][k] for k, v in report.items() if k != "log"):
            raise ValueError("inputs changed")
        report = saved["report"]
        net.load_state_dict(saved["model"])
        opt.load_state_dict(saved["opt"])
        sch.load_state_dict(saved["sch"])
        rng.setstate(saved["rng"])
        torch.set_rng_state(saved["random"])
        first = report["log"][-1]["step"] + 1
        start -= report["log"][-1]["elapsed"]
    for step in range(first, steps + 1):
        if participants and rng.random() < 0.45:
            rows = [episode(rng) for _ in range(size)]
            detailed = False
            if rng.random() < 0.14:
                # Declarative transfers look similar to questions. Keep these as negative examples.
                rows = [
                    Exercise("ordinary", x.turns[:-1], x.turns[-1], ()) if len(x.turns) > 1 else x
                    for x in rows
                ]
        else:
            rows, detailed = exercises(rng, size)
        compress = detailed and step > 1250 and rng.random() < 0.48
        opt.zero_grad(set_to_none=True)
        loss, stats = objectives(net, rows, detailed, rng, compress)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.7, error_if_nonfinite=True)
        opt.step()
        sch.step()
        if step == 1 or step % 500 == 0 or step == steps:
            row = dict(
                step=step,
                elapsed=round(time.monotonic() - start, 1),
                loss=round(float(loss.detach()), 5),
                **stats,
            )
            report["log"].append(row)
            print(row, flush=True)
            torch.save(
                dict(
                    model=net.state_dict(),
                    report=report,
                    opt=opt.state_dict(),
                    sch=sch.state_dict(),
                    rng=rng.getstate(),
                    random=torch.get_rng_state(),
                ),
                tmp,
            )
            tmp.replace(snap)
    trained = dict(model=net.state_dict(), outcomes=OUTCOMES, length=LENGTH, d=net.d)
    if participants:
        trained["forms"] = FORMS
    torch.save(trained, tmp)
    tmp.replace(target)
    report["sha256"] = digest(target)
    (ROOT / f"results/train_{name}.json").write_text(json.dumps(report, indent=2), encoding="utf8")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--participants", action="store_true")
    ap.add_argument("--steps", type=int, default=27000)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--size", type=int, default=12)
    train(**vars(ap.parse_args()))

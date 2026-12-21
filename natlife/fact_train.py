"""Train the compact N1 reader on independent synthetic streams. No evaluation probes are imported."""

import argparse
import json
import time
from dataclasses import replace
from random import Random

import torch

from .concept_train import ROOT
from .continual import digest
from .fact_exercises import sample
from .fact_model import LENGTH, OUTCOMES, Facts, fact_loss
from .timeline import batch_text, symbols
from .turn_perception import contextual


def draw(rng, heldout=False, ordinary=True):
    item = sample(rng, heldout)
    if ordinary and rng.random() < 0.23:
        if rng.random() < 0.32:
            q = rng.choice(sample(rng, heldout).turns)
        else:
            while True:
                q, label, _ = contextual(rng)
                if (
                    label not in ("time_ask", "place_ask", "hint", "self_remember")
                    and len(list(symbols(q))) <= 58
                ):
                    break
        return replace(item, question=q, answers=(), family="ordinary")
    return item


def batch(rows):
    t = max(len(row.turns) for row in rows)
    encoded = [[list(symbols(text)) for text in x.turns] for x in rows]
    w = max(len(line) for example in encoded for line in example) + 2
    lag = []
    inputs = []
    labels = []
    starts = []
    lengths = []
    for scenes, item in zip(encoded, rows, strict=True):
        gap = t - len(scenes)
        padded = [[1, *line, 2] + [0] * (w - len(line) - 2) for line in scenes]
        inputs.append(padded + [[0] * w] * gap)
        lag.append(list(reversed(range(len(scenes)))) + [0] * gap)
        labels.append(0 if item.family == "ordinary" else 1 + len(item.answers))
        positions = []
        widths = []
        for turn, left, right in item.answers:
            text = item.turns[turn]
            begin = len(list(symbols(text[:left])))
            size = len(list(symbols(text[left:right])))
            if not 1 <= size <= LENGTH or not 0 <= left < right <= len(text):
                raise ValueError("invalid answer span " + str(item))
            positions.append(turn * w + begin + 1)
            widths.append(size - 1)
        starts.append(positions + [-1] * (2 - len(positions)))
        lengths.append(widths + [-1] * (2 - len(widths)))
    return (
        torch.tensor(inputs),
        batch_text([r.question for r in rows])[0],
        torch.tensor(lag),
        torch.tensor(labels),
        torch.tensor(starts),
        torch.tensor(lengths),
    )


@torch.inference_mode()
def metrics(net, rows, ablate=""):
    records, questions, lag, kind, start, width = batch(rows)
    out = net(records, questions, lag, ablate=ablate)
    status = out.kind.argmax(-1) == kind
    pos = out.start.argmax(-1)
    claimed = out.length.argmax(-1).gather(2, pos[:, :, None]).squeeze(2)
    same = pos == start
    turn = pos // records.size(-1) == start // records.size(-1)
    match = ((start < 0) | (same & (claimed == width))).all(1) & status
    return dict(
        items=len(rows),
        kind=int(status.sum()),
        answers=int((start >= 0).sum()),
        source=int(((start >= 0) & turn).sum()),
        position=int(same.sum()),
        exact=int(match.sum()),
    )


def train(steps=10800, batch_size=24, threads=3, seed=34619, resume=False, name="n1_facts"):
    torch.set_num_threads(threads)
    torch.manual_seed(seed)
    rng = Random(seed)
    transferring = name == "n1_cues"
    if transferring:
        from .fact_model import load_facts
        from .fact_variation import varied

        parent = ROOT / "adapters" / "n1_facts.pt"
        ancestry = json.loads((ROOT / "results" / "train_n1_facts.json").read_text(encoding="utf8"))
        if digest(parent) != ancestry["sha256"]:
            raise ValueError("unfinished fact checkpoint")
        model = load_facts("n1_facts")
    else:
        model = Facts()
    opt = torch.optim.AdamW(
        model.parameters(), lr=0.0011 if transferring else 0.0019, weight_decay=0.008
    )
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=0.00023)
    path = ROOT / "adapters" / (name + ".pt")
    snap = path.with_suffix(".resume")
    report = dict(
        seed=seed,
        batch=batch_size,
        steps=steps,
        parameters=sum(p.numel() for p in model.parameters()),
        data=digest(ROOT / "fact_exercises.py"),
        model=digest(ROOT / "fact_model.py"),
        log=[],
    )
    if transferring:
        report.update(
            parent=digest(parent),
            variation=digest(ROOT / "fact_variation.py"),
            social=digest(ROOT / "social_exercises.py"),
        )
    start = time.monotonic()
    first = 1
    if resume:
        state = torch.load(snap, weights_only=True, map_location="cpu")
        if any(x != state["report"][k] for k, x in report.items() if k != "log"):
            raise ValueError("training inputs changed")
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["opt"])
        schedule.load_state_dict(state["schedule"])
        rng.setstate(state["rng"])
        torch.set_rng_state(state["torch"])
        report = state["report"]
        first = state["step"] + 1
        start -= report["log"][-1]["elapsed"]
    print({k: v for k, v in report.items() if k != "log"}, flush=True)
    for i in range(first, steps + 1):
        model.train()
        if transferring:
            rows = [varied(rng) for _ in range(batch_size)]
            if rng.random() < 0.17:
                noisy = []
                for row in rows:
                    distractor = sample(rng)
                    while distractor.family == row.family:
                        distractor = sample(rng)
                    extra = distractor.turns
                    if rng.random() < 0.5:
                        noisy.append(
                            replace(
                                row,
                                turns=extra + row.turns,
                                answers=tuple((i + len(extra), l, r) for i, l, r in row.answers),
                            )
                        )
                    else:
                        noisy.append(replace(row, turns=row.turns + extra))
                rows = noisy
        else:
            rows = [draw(rng) for _ in range(batch_size)]
        x, q, d, y, positions, lengths = batch(rows)
        # Replace a few symbols consistently across the query and every record.
        if rng.random() < 0.42:
            active = q[(q >= 264) & (q < 21256)]
            if active.numel():
                a = int(active[rng.randrange(len(active))])
                replacement = rng.randrange(264, 21256)
                for r in (x, q):
                    r.masked_fill_(r == a, replacement)
        if transferring:
            # Character-consistent substitution makes the copy channel useful for novel names.
            mask = torch.rand(22024) < rng.uniform(0, 0.115)
            mask[:264] = False
            mask[21256:] = False
            dictionary = torch.arange(22024)
            random_ids = torch.randint(264, 21256, dictionary.shape)
            dictionary = torch.where(mask, random_ids, dictionary)
            x, q = dictionary[x], dictionary[q]
        q.masked_fill_((q >= 8) & (torch.rand(q.shape) < 0.035), 3)
        opt.zero_grad(set_to_none=True)
        out = model(x, q, d)
        loss = fact_loss(out, y, positions, lengths)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0, error_if_nonfinite=True)
        opt.step()
        schedule.step()
        if i == 1 or i % 100 == 0 or i == steps:
            model.eval()
            dev = Random(17115)
            m = metrics(model, [draw(dev) for _ in range(48)])
            row = dict(
                step=i,
                loss=round(float(loss.detach()), 4),
                elapsed=round(time.monotonic() - start, 1),
                **m,
            )
            print(row, flush=True)
            report["log"].append(row)
        if i % 500 == 0 or i == steps:
            temp = snap.with_suffix(".training")
            torch.save(
                dict(
                    report=report,
                    step=i,
                    model=model.state_dict(),
                    opt=opt.state_dict(),
                    schedule=schedule.state_dict(),
                    rng=rng.getstate(),
                    torch=torch.get_rng_state(),
                ),
                temp,
            )
            temp.replace(snap)
            tmp = path.with_suffix(".pending")
            torch.save(
                dict(outcomes=OUTCOMES, length=LENGTH, d=model.d, model=model.state_dict(), step=i), tmp
            )
            tmp.replace(path)
    report["sha256"] = digest(path)
    (ROOT / "results" / ("train_" + name + ".json")).write_text(
        json.dumps(report, indent=2), encoding="utf8"
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=10800)
    ap.add_argument("--threads", type=int, default=3)
    ap.add_argument("--batch-size", type=int, default=24)
    ap.add_argument("--name", choices=("n1_facts", "n1_facts_pilot", "n1_cues"), default="n1_facts")
    ap.add_argument("--resume", action="store_true")
    train(**vars(ap.parse_args()))

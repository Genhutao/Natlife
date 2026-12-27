"""Consolidate two checkpoints into one reader using training-only replay.

The old encoder teaches clue, span and timing distributions. The newer
encoder teaches which revision (if any) is licensed by the previous outcome.
Neither model sees evaluation rows during consolidation.
"""

import argparse
import json
from hashlib import sha256
from time import monotonic

import torch
from torch.nn import functional as F

from .concept_train import ROOT
from .continual import digest
from .listening import CUES, EVENTS
from .listening_edits import MOVES, NAME, SCHEMA, load
from .listening_edits_fit import record
from .listening_joint import LABELS
from .listening_turns_fit import BASE, blocks, read, sources
from .quantity_net import code

REVISION = NAME + "b2"


def files():
    return {**sources(), "listening_consolidate.py": digest(ROOT / "listening_consolidate.py")}


def teachers():
    old, samples, held = read()
    new = json.loads((ROOT / "results" / ("train_" + REVISION + ".json")).read_text("utf8"))
    if (
        new["sources"] != sources()
        or new["parent"] != BASE
        or new["parent_sha256"] != old["sha256"]
        or new["teacher"] != old["teacher"]
        or new["sha256"] != digest(ROOT / "adapters" / (REVISION + ".pt"))
    ):
        raise ValueError("revision checkpoint or parent drift")
    return old, new, samples, held


def divergence(student, teacher, temperature=1.75):
    # Do not give padding a share of the distillation mass. Both projections
    # use -1e4 for a padded span key, including for an all-empty span target.
    distance = F.kl_div(
        F.log_softmax(student / temperature, -1),
        F.softmax(teacher.detach() / temperature, -1),
        reduction="none",
    )
    return distance.sum(-1).mean() * (temperature**2)


def loss(student, original, revision, rows):
    records, timing, events, move, after = zip(*rows, strict=True)
    ids = code([x.text for x in records])
    prior = torch.tensor([EVENTS.index(x) for x in events])
    cue, span, when, edits, facts = student.multi(*ids, prior)
    with torch.no_grad():
        event0, pointer0, when0 = original.joint(*ids)
        _, _, _, operation1, fact1 = revision.multi(*ids, prior)

    def ce(scores, names, target):
        labels = torch.tensor([names.index(x) if x else -100 for x in target])
        per = F.cross_entropy(scores, labels, label_smoothing=0.002, reduction="none")
        return per.sum() / labels.ne(-100).sum().clamp_min(1)

    loc = torch.tensor([(x.start, x.stop) if x.supervise else (-100, -100) for x in records])
    addr = F.cross_entropy(span.flatten(0, 1), loc.flatten(), reduction="none").view_as(loc)
    bound = (addr * torch.where(loc > 0, 3.0, 0.24)).mean()
    retain = (
        divergence(cue, event0)
        + 0.6 * divergence(when, when0)
        + 0.3 * divergence(span, pointer0)
    )
    # Classify the revision on every labelled row. Do not force a unique
    # replacement for a question, a quotation, or an underspecified denial.
    mask = torch.tensor([bool(x) for x in after])
    repair = divergence(edits, operation1)
    if mask.any():
        repair = repair + 0.65 * divergence(facts[mask], fact1[mask])
    gold = (
        ce(cue, CUES, [x.label for x in records])
        + 0.55 * ce(when, LABELS, timing)
        + bound
        + 0.8 * ce(edits, MOVES, move)
        + 0.62 * ce(facts, EVENTS, after)
    )
    return gold + 1.5 * retain + 0.9 * repair


def train(tag, steps, width, seed):
    if not tag.isalnum() or steps < 20 or width < 42:
        raise ValueError("invalid run")
    name = NAME + tag
    out = ROOT / "adapters" / (name + ".pt")
    log = ROOT / "results" / ("train_" + name + ".json")
    if out.exists() or log.exists():
        raise FileExistsError(name)
    used = files()
    base, newer, samples, held = teachers()
    torch.manual_seed(seed)
    parent = load(BASE)
    first = parent.reader.requires_grad_(False)
    second = load(REVISION).reader.requires_grad_(False)
    model = load(BASE).reader.train()
    # The two networks share the frozen alphabet. Start the new projections
    # from the repair specialist, and the trunk from the old event reader.
    if not torch.equal(first.words.weight, second.words.weight):
        raise ValueError("incompatible alphabet")
    model.words.requires_grad_(False)
    model.memory.load_state_dict(second.memory.state_dict())
    model.fuse.load_state_dict(second.fuse.state_dict())
    with torch.no_grad():
        model.meaning.weight[-64:].copy_(second.meaning.weight[-64:])
        model.meaning.bias[-64:].copy_(second.meaning.bias[-64:])
    fast = [p for m in (model.fuse, model.memory, model.meaning) for p in m.parameters()]
    slow = [p for p in model.parameters() if p.requires_grad and not any(p is t for t in fast)]
    opt = torch.optim.AdamW([dict(params=fast), dict(params=slow)], weight_decay=0.006)
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=(0.00094, 0.00015), total_steps=steps, pct_start=0.1,
        div_factor=5.0, final_div_factor=5.0,
    )
    batches = blocks(seed, width, samples, held)
    history = []
    begin = monotonic()
    h = sha256()
    for i in range(1, steps + 1):
        batch = next(batches)
        record(h, batch)
        opt.zero_grad(set_to_none=True)
        value = loss(model, first, second, batch)
        value.backward()
        torch.nn.utils.clip_grad_norm_(fast + slow, 1.0, error_if_nonfinite=True)
        opt.step()
        schedule.step()
        if i % 250 == 0 or i == steps:
            history.append(
                dict(step=i, seconds=round(monotonic() - begin, 2), loss=round(float(value.detach()), 6))
            )
            print(name, history[-1], flush=True)
    if files() != used or any(
        digest(ROOT / "adapters" / m["checkpoint"]) != m["sha256"] for m in (base, newer)
    ):
        raise ValueError("source changed")
    with out.open("xb") as f:
        torch.save(
            dict(schema=SCHEMA, reader=model.state_dict(), link=parent.link.state_dict(),
                 history_sha256=h.hexdigest()), f,
        )
    meta = dict(
        tag=tag, seed=seed, steps=steps, width=width, history=history, sources=used,
        parent=BASE, parent_sha256=base["sha256"], revision=REVISION,
        revision_sha256=newer["sha256"], row_sha256=h.hexdigest(), teacher=base["teacher"],
        parameters=sum(p.numel() for p in fast + slow), checkpoint=out.name, sha256=digest(out),
        scope="Single event and revision reader. Two teachers on fit-only replay, no runtime ensemble.",
    )
    with log.open("x", encoding="utf8") as f:
        json.dump(meta, f, indent=2)
        f.write("\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("tag")
    cli.add_argument("--steps", type=int, default=3500)
    cli.add_argument("--width", type=int, default=48)
    cli.add_argument("--seed", type=int, default=711721)
    torch.set_num_threads(1)
    train(**vars(cli.parse_args()))

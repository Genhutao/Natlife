"""Adapt N1's existing floor reader with negation and participant contrasts."""

import argparse
import json
from collections import Counter
from hashlib import sha256
from random import Random

import torch
from torch.nn import functional as F

from .concept_train import ROOT
from .continual import digest
from .floor_observation import lesson
from .initiative_model import EXTRA, Openness
from .neural_dialogue import restore
from .timeline import batch_text, symbols
from .turntaking import load_floor
from .turntaking_phrases import examples
from .voice_scope_course import contrast, normalize, paired
from .voice_scope_probes import reserved

PARENT = "n1_participation"
NAME = "n1_voice_coupled"


def replay(exclude):
    src = ROOT / "adapters/studio/wide83.breadth.jsonl"
    h = digest(src)
    if h != json.loads((ROOT / "results/breadth_wide83.json").read_text("utf8"))["sha256"]:
        raise ValueError("unexpected archive")
    old = set()
    for line in src.read_text("utf8").splitlines():
        row = json.loads(line)
        if row["part"] == "train":
            for dialogue in row["dialogues"]:
                for turn in dialogue:
                    u = turn["u"]
                    if 2 < len(list(symbols(u))) <= 40 and normalize(u) not in exclude:
                        old.add(u)
    return sorted(old), h


def train(steps=2690, seed=227147, name=NAME):
    if not name.isidentifier() or steps < 1:
        raise ValueError("invalid run")
    output = ROOT / "adapters" / (name + ".pt")
    report = ROOT / "results" / ("train_" + name + ".json")
    if output.exists() or report.exists():
        raise FileExistsError(name)
    torch.set_num_threads(1)
    rng = Random(seed)
    torch.manual_seed(seed)
    net = load_floor(PARENT)
    teacher = load_floor(PARENT)
    net.couple()
    sensor = Openness()
    original = restore("n1_timing")
    if original["signals"] != EXTRA:
        raise ValueError("different invitation inventory")
    sensor.load_state_dict(original["model"])
    sensor.eval()
    net.encoder.train()
    net.gru.requires_grad_(False)
    net.choose.requires_grad_(False)
    frozen = {normalize(s) for s in reserved()}
    old, h = replay(frozen)
    seen = set()
    stats = Counter()
    spoken = [(s, v) for s, v in examples(False) if normalize(s) not in frozen]
    params = [p for p in net.encoder.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=0.000105)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=0.000012)
    logs = []
    for j in range(steps):
        rows = []
        intent = []
        while len(rows) < 22:
            group = paired(rng) if rng.random() < 0.48 else contrast(rng)
            if all(
                normalize(x.text) not in frozen and 0 < len(list(symbols(x.text))) <= 90 for x in group
            ):
                rows.extend((x.text, x.cue) for x in group)
                intent.extend(x.initiative for x in group)
        while len(rows) < 44:
            text, code = lesson(rng) if rng.random() < 0.65 else rng.choice(spoken)
            if normalize(text) not in frozen:
                rows.append((text, code))
        text, labels = zip(*rows, strict=True)
        stats.update(labels)
        # Keep the parent's soft distribution on unrelated natural language.
        # Never assume every previously unseen request granted the floor.
        batch = (*text, *rng.sample(old, 8))
        seen.update(sha256(normalize(s).encode()).digest() for s in batch)
        ids, lengths = batch_text(batch)
        targets = torch.tensor([net.cues.index(c) for c in labels])
        with torch.no_grad():
            prior = teacher.encoder(ids, lengths)[0]
            prior_intent = sensor(ids, lengths)[0]
        ids.masked_fill_((ids >= 8) & (torch.rand(ids.shape) < 0.009), 3)
        together, _, aux = net.encoder(ids, lengths)
        logits, residual = torch.split(together, [len(net.cues) - 1, len(EXTRA)], dim=-1)
        invitations = prior_intent + residual
        goal = torch.tensor([EXTRA.index(i) for i in intent])
        invited = F.cross_entropy(invitations[: len(intent)], goal, label_smoothing=0.01)
        remain = F.kl_div(
            (invitations[len(intent) :] / 1.5).log_softmax(-1),
            (prior_intent[len(intent) :] / 1.5).softmax(-1),
            reduction="batchmean",
        )
        supervised = F.cross_entropy(logits[: len(text)], targets, label_smoothing=0.009)
        valid = prior[: len(text)].argmax(-1) == targets
        kl = F.kl_div((logits / 1.8).log_softmax(-1), (prior / 1.8).softmax(-1), reduction="none").sum(
            -1
        )
        align = (kl[:44] * valid).mean() + kl[44:].mean()
        # The same recurrent controller must hear the requests even after idle steps.
        cue = torch.eye(len(net.cues))
        obs = cue[
            [
                net.cues.index(rng.choice(("ordinary", "idle", "release", "limit")))
                for _ in range(rng.randrange(1, 8))
            ]
        ]
        _, state = net(obs[None])
        pred, _ = net(F.pad(logits[:22].softmax(-1), (0, 1))[:, None], state.repeat(1, 22, 1))
        turn_loss = F.cross_entropy(
            pred[:, 0],
            torch.tensor(
                [
                    net.actions.index(
                        "quiet" if v in ("mute", "hold") else "listen" if v == "hear" else "pass"
                    )
                    for v in labels[:22]
                ]
            ),
        )
        loss = (
            supervised + 0.75 * align + 0.12 * turn_loss + 0.003 * aux + 0.38 * invited + 0.52 * remain
        )
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
        opt.step()
        sched.step()
        if j % 150 == 0 or j + 1 == steps:
            logs.append(dict(step=j + 1, loss=round(float(loss.detach()), 5), unique=len(seen)))
            print(logs[-1], flush=True)
    if {sha256(t.encode()).digest() for t in frozen} & seen:
        raise ValueError("probe overlap")
    meta = dict(
        name=name,
        seed=seed,
        parent=PARENT,
        sensor=digest(ROOT / "adapters/n1_timing.pt"),
        parent_hash=digest(ROOT / "adapters" / (PARENT + ".pt")),
        steps=steps,
        sources={
            n: digest(ROOT / n)
            for n in (
                "voice_scope_fit.py",
                "initiative_model.py",
                "voice_scope_course.py",
                "voice_scope_probes.py",
                "floor_observation.py",
                "turntaking.py",
                "turntaking_phrases.py",
                "dialogue_state.py",
                "timeline.py",
                "model.py",
            )
        },
        trainable=sum(p.numel() for p in params),
        log=logs,
        seen=sha256(b"".join(sorted(seen))).hexdigest(),
        labels=stats,
        archive=h,
        paired=steps * 11,
        natural_pool=len(old),
        replay=steps * 8,
        excluded=len(frozen),
        scope="The same reader learns the speech act and an additive correction to invitation logits. Both the recurrent controller and the recovery reader are unchanged. Probe exclusions cover this adaptation, not older training.",
    )
    with output.open("xb") as file:
        torch.save(
            dict(cues=net.cues, actions=net.actions, model=net.state_dict(), invitation=EXTRA), file
        )
    with report.open("x", encoding="utf8") as file:
        json.dump(dict(meta, sha256=digest(output)), file, indent=2)
        file.write("\n")
    print("done", name, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--steps", type=int, default=2690)
    cli.add_argument("--seed", type=int, default=227147)
    cli.add_argument("--name", default=NAME)
    train(**vars(cli.parse_args()))

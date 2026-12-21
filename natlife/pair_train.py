"""Paired composition experiments. Execute only the independent evaluator after freezing weights."""

import argparse
import json
import time
from hashlib import sha256
from random import Random

import torch

from .compositional_code import load_contextual, warm_start
from .concept_train import ROOT
from .contest_practice import samples
from .continual import digest
from .paired_verify import training
from .plan_program import MAX_ARGS, STRUCTURES, PlanningProgram, blueprint, paraphrase
from .program_model import BOS, EOS, lex, vocabulary
from .program_train import compositional_rows, split
from .timeline import batch_text

MODES = ("n1_replay", "n1_pairs", "n1_delta")


def expand(base, words):
    """Transfer the vocabulary-dependent axes of the planner as well as the writer."""
    model = warm_start(base, words, PlanningProgram)
    with torch.no_grad():
        idx = torch.tensor(
            [
                *range(MAX_ARGS),
                *(MAX_ARGS + words.index(w) for w in base.words),
                *range(MAX_ARGS + len(words), MAX_ARGS + len(words) + 2 * len(STRUCTURES)),
            ]
        )
        model.plan[-1].weight.index_copy_(0, idx, base.plan[-1].weight)
        model.plan[-1].bias.index_copy_(0, idx, base.plan[-1].bias)
        model.revise[0].weight.zero_()
        model.revise[0].weight.index_copy_(1, idx, base.revise[0].weight)
    return model


def pair_ids(rows):
    """Match both edges of the product, without using any held-out question."""
    if any(r.heldout for r in rows):
        raise ValueError("unexpected evaluation data")
    from .paired_programs import _SECOND

    partners = {variant(i).name: variant(not i).name for variant in _SECOND for i in (False, True)}
    pairs = []
    for j, a in enumerate(rows):
        for i, b in enumerate(rows[:j]):
            if a.family == b.family and a.second == b.second and a.first != b.first:
                pairs.append((i, j))
            if a.first == b.first and a.second == partners[b.second]:
                pairs.append((i, j))
    return pairs


def prepare():
    replay = [(q, p, p) for q, p in split()[0]]
    replay.extend(compositional_rows(True, True))
    replay.extend(samples())
    additions = training()
    if len({p for q, p, f in replay}) != 1025:
        raise ValueError("replay differs from previous training")
    if {x.source for x in additions} & {p for q, p, f in replay}:
        raise ValueError("new programs not distinct")
    pairs = pair_ids(additions)
    words = vocabulary([p for q, p, f in replay] + [row.source for row in additions])
    return replay, additions, pairs, words


def train(mode, steps=5200, threads=3, seed=176913, resume=False):
    if mode not in MODES:
        raise ValueError(mode)
    torch.set_num_threads(threads)
    torch.manual_seed(seed)
    rng = Random(seed)
    replay, added, matching, words = prepare()
    parent = ROOT / "adapters/n1_planning.pt"
    ancestry = json.loads((ROOT / "results/train_n1_planning.json").read_text(encoding="utf8"))
    replay_hash = sha256(
        json.dumps([(q, p) for q, p, _ in replay], ensure_ascii=False).encode()
    ).hexdigest()
    if digest(parent) != ancestry["sha256"] or ancestry["sha256_train"] != replay_hash:
        raise ValueError("wrong parent or replay")
    model = expand(load_contextual(parent), words).train()
    lookup = {s: i for i, s in enumerate(words)}
    all_rows = replay + [(q, r.source, "paired_" + r.family) for r in added for q in r.questions]
    families = sorted({family for q, p, family in all_rows})
    plans = {p: blueprint(p, words) for p in sorted({p for q, p, f in all_rows})}
    targets = {p: [BOS, *(lookup[t] for t in lex(p)), EOS] for p in plans}
    replay = sorted(replay, key=lambda r: len(targets[r[1]]))
    head = torch.nn.Linear(model.writer.hidden_size, len(families))
    params = [*model.parameters(), *head.parameters()]
    optim = torch.optim.AdamW(params, lr=0.00032, weight_decay=0.012)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optim, steps, 0.000085)
    contrast = 0.15 if mode == "n1_delta" else 0.0
    dest = ROOT / "adapters" / (mode + ".pt")
    report = dict(
        mode=mode,
        steps=steps,
        threads=threads,
        seed=seed,
        batch=10,
        contrast=contrast,
        parameters=sum(p.numel() for p in model.parameters()),
        trainable=sum(p.numel() for p in model.parameters() if p.requires_grad),
        parent=digest(parent),
        replay_sha256=replay_hash,
        paired_hash=sha256(
            json.dumps([(r.questions, r.source) for r in added], ensure_ascii=False).encode()
        ).hexdigest(),
        vocabulary=len(words),
        pairs=len(matching),
        replay=len(replay),
        new=0 if mode == "n1_replay" else len(added),
        log=[],
    )
    start = time.monotonic()
    snapshot = dest.with_suffix(".resume")
    first = 1
    if resume:
        saved = torch.load(snapshot, weights_only=True, map_location="cpu")
        state = saved["report"]
        if any(v != state[k] for k, v in report.items() if k != "log"):
            raise ValueError("changed setup")
        report = state
        model.load_state_dict(saved["model"])
        head.load_state_dict(saved["head"])
        optim.load_state_dict(saved["optimizer"])
        schedule.load_state_dict(saved["schedule"])
        rng.setstate(saved["rng"])
        torch.set_rng_state(saved["torch"])
        start -= state["log"][-1]["elapsed"]
        first = state["log"][-1]["step"] + 1
    print({k: v for k, v in report.items() if k != "log"}, flush=True)
    hits = [0, 0]
    counts = [0, 0]
    for step in range(first, steps + 1):
        paired = mode != "n1_replay" and step % 2 == 0
        if paired:
            batch = []
            for j in range(5):
                phrasing = rng.randrange(3)
                pair = rng.choice(matching)
                if rng.random() < 0.5:
                    pair = pair[::-1]
                for idx in pair:
                    r = added[idx]
                    batch.append((r.questions[phrasing], r.source, "paired_" + r.family))
            q = [x[0] for x in batch]
        else:
            middle = rng.randrange(len(replay))
            batch = rng.sample(replay[max(0, middle - 75) : middle + 76], 10)
            q = [
                paraphrase(
                    rng.choice(
                        (
                            "",
                            "",
                            "请用 Python 3 实现函数 solve，按题目变量顺序传参，只输出完整代码。",
                            "用Python写成solve。",
                        )
                    )
                    + q,
                    rng,
                )
                for q, p, f in batch
            ]
        ids, lengths = batch_text(q)
        if not paired:
            ids.masked_fill_((torch.rand(ids.shape) < 0.024) & (ids >= 8), 3)
        y = torch.nn.utils.rnn.pad_sequence(
            [torch.tensor(targets[p]) for q, p, f in batch], batch_first=True
        )
        hints = (
            head,
            torch.tensor([families.index(f) for q, p, f in batch]),
            torch.tensor([plans[p] for q, p, f in batch]),
        )
        optim.zero_grad(set_to_none=True)
        loss, exact = model.loss(ids, lengths, y, hints, paired=paired, contrast=contrast)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
        optim.step()
        schedule.step()
        hits[int(paired)] += int(exact)
        counts[int(paired)] += len(q)
        if step == 1 or step % 200 == 0 or step == steps:
            row = dict(
                step=step,
                loss=round(float(loss.detach()), 5),
                elapsed=round(time.monotonic() - start, 1),
                teacher_forced=[
                    round(a / b, 4) if b else None for a, b in zip(hits, counts, strict=True)
                ],
            )
            report["log"].append(row)
            print(row, flush=True)
            hits = [0, 0]
            counts = [0, 0]
            if step % 600 == 0:
                tmp = dest.with_suffix(".saving")
                torch.save(
                    dict(
                        model=model.state_dict(),
                        head=head.state_dict(),
                        optimizer=optim.state_dict(),
                        schedule=schedule.state_dict(),
                        rng=rng.getstate(),
                        torch=torch.get_rng_state(),
                        report=report,
                    ),
                    tmp,
                )
                tmp.replace(snapshot)
    tmp = dest.with_suffix(".pending")
    torch.save(model.checkpoint(), tmp)
    tmp.replace(dest)
    report["sha256"] = digest(dest)
    (ROOT / "results" / f"train_{mode}.json").write_text(json.dumps(report, indent=2), encoding="utf8")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=MODES)
    p.add_argument("--steps", type=int, default=5200)
    p.add_argument("--threads", type=int, default=3)
    p.add_argument("--resume", action="store_true")
    train(**vars(p.parse_args()))

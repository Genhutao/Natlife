"""Learn the split from programs in the training partition, plus standalone procedures."""

import argparse
import json
import time
from collections import defaultdict
from hashlib import sha256
from random import Random

import torch
from torch import nn

from .compositional_code import load_contextual
from .concept_train import ROOT
from .continual import digest
from .pair_train import expand, prepare
from .phase_program import PhaseProgram
from .plan_program import blueprint, paraphrase
from .program_model import BOS, EOS, lex, vocabulary
from .timeline import batch_text


def edges(rows):
    # Infer an operator's shared continuation from at least two distinct training programs.
    families = defaultdict(list)
    if any(r.heldout for r in rows):
        raise ValueError("cannot learn from reserved combination")
    for row in rows:
        families[row.second].append(lex(row.source))
    result = {}
    for name, group in families.items():
        if len(group) < 2:
            raise ValueError("ambiguous suffix")
        k = 0
        for chars in zip(*(s[::-1] for s in group)):
            if len(set(chars)) != 1:
                break
            k += 1
        if k < 2 or k >= min(len(s) for s in group):
            raise ValueError("no independent stages")
        result[name] = k
    return result


def preparations():
    from .technique_practice import samples

    replay, added, matched, _ = prepare()
    new = list(samples())
    report = json.loads((ROOT / "results/technique_corpus.json").read_text(encoding="utf8"))
    fingerprint = sha256()
    for entry in new:
        fingerprint.update(json.dumps(entry, ensure_ascii=False).encode())
    if fingerprint.hexdigest() != report["stream_sha256"] or report["failures"] or not new:
        raise ValueError("unverified algorithm lessons")
    if {p for q, p, f in new} & ({p for q, p, f in replay} | {r.source for r in added}):
        raise ValueError("unexpected overlap with replay")
    return replay, added, matched, new


def train(steps=8500, threads=2, seed=39117, resume=False, variety=False, linked=False):
    torch.set_num_threads(threads)
    torch.manual_seed(seed)
    rng = Random(seed)
    variety = linked or variety
    model_name = "n1_linked" if linked else "n1_variety" if variety else "n1_phases"
    if variety:
        from .compositional_code import warm_start
        from .variety_corpus import equivalent_groups, paired_batch
        from .variety_corpus import prepare as load_data
        from .variety_program import LinkedProgram, VarietyProgram, alignment

        replay, added, matched, new = load_data(linked=linked)
        groups = equivalent_groups(replay + new)
    else:
        replay, added, matched, new = preparations()
    boundary = edges(added)
    stages = {r.source: boundary[r.second] for r in added}
    first = sorted({x.first for x in added})
    second = sorted({x.second for x in added})
    sources = sorted({p for q, p, f in replay + new} | set(stages))
    words = vocabulary(sources)
    ancestor = "n1_breadth" if variety else "n1_delta"
    base = ROOT / f"adapters/{ancestor}.pt"
    meta = json.loads((ROOT / f"results/train_{ancestor}.json").read_text(encoding="utf8"))
    if digest(base) != meta["sha256"]:
        raise ValueError("unexpected parent")
    if variety:
        parent = warm_start(load_contextual(base), words)
        cls = LinkedProgram if linked else VarietyProgram
        net = cls(words, parent.config, parent.writer.hidden_size)
    else:
        parent = expand(load_contextual(base), words)
        net = PhaseProgram(words, parent.config, parent.writer.hidden_size)
    result = net.load_state_dict(parent.state_dict(), strict=False)
    if result.unexpected_keys:
        raise ValueError(result)
    heads = nn.ModuleList([nn.Linear(net.writer.hidden_size, len(block)) for block in (first, second)])
    extra = list(heads.parameters()) + [p for k, p in net.named_parameters() if k in result.missing_keys]
    inherited = [
        p for k, p in net.named_parameters() if p.requires_grad and k not in result.missing_keys
    ]
    del parent
    opt = torch.optim.AdamW(
        [dict(params=extra, lr=0.00092), dict(params=inherited, lr=0.00048 if variety else 0.00024)],
        weight_decay=0.012,
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=0.000056)
    index = {s: i for i, s in enumerate(words)}
    seq = {p: torch.tensor([BOS, *(index[w] for w in lex(p)), EOS]) for p in sources}
    replay.sort(key=lambda item: len(seq[item[1]]))
    new.sort(key=lambda item: len(seq[item[1]]))
    times = {}
    for program, sequence in seq.items():
        count = len(sequence) - 1
        k = stages.get(program, 0)
        times[program] = torch.tensor(([1] * (count - k - 1) + [2] * (k + 1)) if k else [0] * count)
    targets = {p: blueprint(p, words) for p in sources}
    stats = dict(
        threads=threads,
        steps=steps,
        seed=seed,
        parent=meta["sha256"],
        batch=10,
        parts=boundary,
        programs=len(sources),
        old=len(replay),
        paired=3 * len(added),
        additional=len(new),
        tokens=len(words),
        parameters=sum(p.numel() for p in net.parameters()),
        trainable=sum(p.numel() for p in net.parameters() if p.requires_grad),
        stream=sha256(
            json.dumps(
                [replay, new, [(r.questions, r.source, r.first, r.second) for r in added]],
                ensure_ascii=False,
            ).encode()
        ).hexdigest(),
        log=[],
    )
    if linked:
        stats["excluded"] = ["interval_profit", "technique_mirror_tail"]
        stats["version"] = "linked-v1"
        stats["sources"] = {
            name: digest(ROOT / name)
            for name in ("phase_train.py", "phase_program.py", "variety_program.py", "variety_corpus.py")
        }
    print({k: v for k, v in stats.items() if k != "log"}, flush=True)
    dest = ROOT / f"adapters/{model_name}.pt"
    snap = dest.with_suffix(".resume")
    tmp = dest.with_suffix(".pending")
    start = time.monotonic()
    begin = 1
    if resume:
        r = torch.load(snap, map_location="cpu", weights_only=True)
        if any(v != r["report"][k] for k, v in stats.items() if k != "log"):
            raise ValueError("input changed")
        stats = r["report"]
        net.load_state_dict(r["model"])
        heads.load_state_dict(r["heads"])
        opt.load_state_dict(r["opt"])
        sched.load_state_dict(r["sched"])
        rng.setstate(r["rng"])
        torch.set_rng_state(r["torch"])
        begin = stats["log"][-1]["step"] + 1
        start -= stats["log"][-1]["elapsed"]
    streams = 4 if variety else 3
    totals = [0] * streams
    hits = [0] * streams
    measured = 0
    matched_phase = 0
    pad = nn.utils.rnn.pad_sequence
    for step in range(begin, steps + 1):
        if variety:
            stream = rng.choices([0, 1, 2, 3], weights=(0.30, 0.185, 0.285, 0.23))[0]
        else:
            stream = rng.choices([0, 1, 2], weights=(0.43, 0.36, 0.21))[0]
        labels = None
        if stream == 3:
            batch = paired_batch(groups, rng)
        elif stream == 1:
            rows = []
            for _ in range(5):
                i, j = rng.choice(matched)
                if rng.random() < 0.5:
                    i, j = j, i
                rows.extend([added[i], added[j]])
            labels = torch.tensor([[first.index(r.first), second.index(r.second)] for r in rows])
            batch = [(rng.choice(r.questions), r.source) for r in rows]
        else:
            collection = new if stream == 2 else replay
            mid = rng.randrange(len(collection))
            window = 21 if stream == 2 else 74
            batch = [
                (q, p) for q, p, _ in rng.sample(collection[max(0, mid - window) : mid + window + 1], 10)
            ]
        q = [
            paraphrase(
                rng.choice(
                    (
                        "",
                        "",
                        "请用 Python 3 实现函数 solve，按题目变量顺序传参，只输出完整代码。",
                        "用Python写成solve。",
                        "请写在 solve 函数中。",
                    )
                )
                + s,
                rng,
            )
            for s, p in batch
        ]
        ids, lengths = batch_text(q)
        ids.masked_fill_((ids >= 8) & (torch.rand(ids.shape) < 0.018), 3)
        y = pad([seq[p] for s, p in batch], batch_first=True)
        at = pad([times[p] for s, p in batch], batch_first=True)
        plan = torch.tensor([targets[p] for s, p in batch])
        opt.zero_grad(set_to_none=True)
        loss, right, assigned = net.lesson(
            ids,
            lengths,
            y,
            plan,
            at,
            heads if labels is not None else None,
            labels,
            consistency=alignment if stream == 3 else None,
        )
        loss.backward()
        if linked and (step == 1 or step % 500 == 0):
            disconnected = [n for n, p in net.named_parameters() if p.requires_grad and p.grad is None]
            if disconnected:
                raise RuntimeError("missing gradient path: " + ", ".join(disconnected))
            active = [p for p in net.parameters() if p.grad is not None]
            stats["gradient_elements"] = sum(p.numel() for p in active)
            if step == 1:
                stats["first_nonzero"] = sum(int(torch.count_nonzero(p.grad)) for p in active)
        nn.utils.clip_grad_norm_([*extra, *inherited], 1.0, error_if_nonfinite=True)
        opt.step()
        sched.step()
        hits[stream] += right
        totals[stream] += len(batch)
        measured += len(batch)
        matched_phase += assigned
        if step % 250 == 0 or step in (1, steps):
            row = dict(
                step=step,
                elapsed=round(time.monotonic() - start, 1),
                loss=round(float(loss.detach()), 5),
                exact_teacher=[
                    round(h / t, 3) if t else None for h, t in zip(hits, totals, strict=True)
                ],
                phase=round(matched_phase / measured, 4),
            )
            print(row, flush=True)
            stats["log"].append(row)
            totals = [0] * streams
            hits = [0] * streams
            measured = matched_phase = 0
        if step % 500 == 0 or step == steps:
            torch.save(
                dict(
                    model=net.state_dict(),
                    heads=heads.state_dict(),
                    opt=opt.state_dict(),
                    sched=sched.state_dict(),
                    report=stats,
                    torch=torch.get_rng_state(),
                    rng=rng.getstate(),
                ),
                tmp,
            )
            tmp.replace(snap)
    torch.save(net.checkpoint(), tmp)
    tmp.replace(dest)
    stats["sha256"] = digest(dest)
    (ROOT / f"results/train_{model_name}.json").write_text(json.dumps(stats, indent=2), encoding="utf8")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=int, default=8500)
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--variety", action="store_true")
    p.add_argument("--linked", action="store_true")
    train(**vars(p.parse_args()))

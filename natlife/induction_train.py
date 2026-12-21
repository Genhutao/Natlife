"""Train independently on the verified demonstration stream with a structural split."""

import argparse
import json
import math
import time
from collections import defaultdict
from dataclasses import dataclass
from random import Random

import torch

from .concept_train import ROOT
from .continual import digest
from .induction_codec import Codec, encode_arguments, pack, pad, signature
from .induction_model import Induction
from .program_provenance import fingerprint, known, structural


@dataclass
class Program:
    source: str
    form: str
    statements: list
    argc: int
    roles: list
    label: str


def corpus():
    pool = defaultdict(list)
    for question, src, family in known("n1_duplex"):
        pool[src].append(question)
    train, valid = [], []
    for src, questions in pool.items():
        canonical = encode_arguments(src)
        if canonical is None:
            raise ValueError("invalid entry")
        argc, roles = signature(src)
        label = structural(src)
        (valid if int(label, 16) % 10 == 0 else train).append(
            Program(src, canonical, questions, argc, roles, label)
        )
    return train, valid


def transform(rows, codec):
    output = []
    for s in rows:
        code = codec.program(s.form)
        question = [codec.question(t) for t in s.statements]
        output.append((question, code, s.argc - 1, s.roles))
    return sorted(output, key=lambda row: len(row[1]))


def example(rows, rng, n):
    # Length-local minibatches avoid the cost of padding short snippets.
    center = rng.randrange(len(rows))
    far = min(80, len(rows))
    start = max(0, min(len(rows) - far, center - rng.randrange(far)))
    chosen = rng.sample(rows[start : start + far], n)
    texts, code, arity, roles = zip(*chosen, strict=True)
    return (
        pack([rng.choice(t) for t in texts]),
        pad(code),
        torch.tensor(arity),
        torch.tensor(roles, dtype=torch.float),
    )


def save(stem, net, codec, stats):
    dest = ROOT / "adapters" / ("induction_" + stem + ".pt")
    temporary = dest.with_suffix(".pending")
    torch.save(dict(model=net.state_dict(), codec=codec.dump(), architecture="induction-1"), temporary)
    temporary.replace(dest)
    stats = dict(stats, sha256=digest(dest))
    report = ROOT / "results" / ("induction_" + stem + ".json")
    tmp = report.with_suffix(".partial")
    tmp.write_text(json.dumps(stats, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
    tmp.replace(report)


@torch.inference_mode()
def score(net, codec, held, subset=0):
    net.eval()
    items = [(q, p.form, p.argc) for p in held for q in p.statements]
    Random(847149).shuffle(items)
    items = items[: subset or len(items)]
    exact, arity, clean = 0, 0, 0
    for i in range(0, len(items), 16):
        q, program, argc = zip(*items[i : i + 16], strict=True)
        ids, heads = net.best(pack([codec.question(t) for t in q]))
        for ref, expected, raw, g in zip(program, argc, ids.tolist(), heads.tolist(), strict=True):
            proposed = codec.text(raw)
            done = 2 in raw
            exact += int(ref == proposed and done)
            arity += int(g + 1 == expected)
            clean += int(signature(proposed) is not None and done)
    net.train()
    return dict(total=len(items), exact=exact, arity=arity, parseable=clean)


def train(steps=15000, seed=826387, threads=2, stem="writer", full=False):
    if not stem.isidentifier() or threads not in (1, 2) or steps <= 0:
        raise ValueError("invalid training parameters")
    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)
    torch.manual_seed(seed)
    rng = Random(seed)
    clock = time.monotonic()
    train_rows, held = corpus()
    if set(s.label for s in train_rows) & set(s.label for s in held):
        raise ValueError("split overlap")
    if full:
        train_rows.extend(held)
        held = []
    questions = [q for p in train_rows for q in p.statements]
    print("preparing", len(questions), len(train_rows), len(held), flush=True)
    codec = Codec.fit(questions, [p.form for p in train_rows])
    records = transform(train_rows, codec)
    for p in train_rows:
        ids = codec.program(p.form)
        if 3 in ids or codec.text(ids) != p.form:
            raise RuntimeError("irreversible codepiece")
    net = Induction(len(codec.inputs) + 2, len(codec.words))
    params = sum(p.numel() for p in net.parameters())
    stats = dict(
        seed=seed,
        threads=threads,
        steps=steps,
        train_programs=len(records),
        train_questions=len(questions),
        held_programs=len(held),
        inputs=len(codec.inputs),
        units=len(codec.words),
        parameters=params,
        mean_units=round(sum(len(r[1]) for r in records) / len(records), 2),
        max_units=len(records[-1][1]),
        training=fingerprint(
            json.dumps([(p.source, p.statements) for p in train_rows], ensure_ascii=False)
        ),
        source={
            name: digest(ROOT / name)
            for name in ("induction_train.py", "induction_model.py", "induction_codec.py")
        },
        log=[],
    )
    print("model", stats, flush=True)
    opt = torch.optim.AdamW(net.parameters(), lr=0.0025, weight_decay=0.01, foreach=False)

    def ratio(i):
        if i < 250:
            return 0.23 + 0.77 * i / 250
        return 0.085 + 0.915 * (1 + math.cos(math.pi * (i - 250) / max(steps - 250, 1))) / 2

    schedule = torch.optim.lr_scheduler.LambdaLR(opt, ratio)
    exact = errors = seen = 0
    error = 0.0
    for step in range(1, steps + 1):
        batch = example(records, rng, 10)
        loss, good, nwrong = net.loss(*batch)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        if step == 1:
            stats["connected"] = sum(p.numel() for p in net.parameters() if p.grad is not None)
            stats["first_nonzero"] = sum(
                int(p.grad.count_nonzero()) for p in net.parameters() if p.grad is not None
            )
            if params != stats["connected"]:
                raise RuntimeError("gradient path missing")
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        schedule.step()
        seen += 10
        exact += good
        errors += nwrong
        error += loss.item()
        if step % 300 == 0 or step in (1, 30, steps):
            entry = dict(
                step=step,
                elapsed=round(time.monotonic() - clock, 2),
                loss=round(error * 10 / seen, 6),
                token_errors_per_example=round(errors / seen, 4),
                forced_exact=round(exact / seen, 5),
            )
            if held and (step % 3000 == 0 or step == steps):
                entry["independent"] = score(net, codec, held, 0 if step == steps else 112)
            print(entry, flush=True)
            stats["log"].append(entry)
            seen = exact = errors = 0
            error = 0.0
            if step == steps or step % 3000 == 0:
                save(stem if step == steps else stem + "_early", net, codec, stats)
    print("saved", stem, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=15000)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--stem", default="writer")
    parser.add_argument("--full", action="store_true")
    train(**vars(parser.parse_args()))

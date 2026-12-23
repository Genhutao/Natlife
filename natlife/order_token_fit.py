"""Distill a subset of typed programs. Exclude entire value-erased AST families.

No benchmark or evaluation code is imported by the data generator. Validation
reports match rates only. Actual submissions are frozen by a separate driver.
"""

import argparse
import hashlib
import json
from collections import Counter

import torch
from torch.nn import functional as F

from .concept_train import ROOT
from .continual import digest
from .induction_audit import family
from .order_course import held, language
from .order_program import lower
from .order_tokens import END, LIMIT, WINDOW, Emitter, NextToken, codes, lexical, source
from .program_provenance import structural

STORE = ROOT / "adapters"
SEED = 620197
FILES = (
    "order_tokens.py",
    "order_token_fit.py",
    "order_course.py",
    "order_program.py",
    "induction_audit.py",
    "program_provenance.py",
)


def corpus():
    train, dev = {}, {}
    memo = {}
    known = set()
    targets = []
    for item in language():
        text = lower(item)
        if text not in memo:
            tokens = lexical(text)
            if len(tokens) >= LIMIT or structural(source(tokens)) != structural(text):
                raise ValueError("lossy token stream")
            memo[text] = family(text)
        group = memo[text]
        if group is None:
            raise ValueError("unparseable teacher")
        targets.append((item, text, group))
        if held(item):
            known.add(group)
    for item, text, group in targets:
        if group in known:
            dev[item.tokens()] = text
        else:
            train[item.tokens()] = text
    # Every member of any family containing a held combination must be unseen.
    if not train or not dev:
        raise ValueError("empty partition")
    if set(train) & set(dev) or {memo[t] for t in train.values()} & {memo[t] for t in dev.values()}:
        raise ValueError("family leak")
    return train, dev


def inventory(train):
    fields = tuple(tuple(sorted(set(col))) for col in zip(*train, strict=True))
    entries = {p: lexical(text) for p, text in train.items()}
    alphabet = tuple(sorted({t for seq in entries.values() for t in seq}))
    index = {x: i + 2 for i, x in enumerate(alphabet)}
    xs, ys, context = [], [], []
    for j, seq in enumerate(entries.values()):
        codes1 = torch.tensor([0] * WINDOW + [index[x] for x in seq] + [END])
        context.append(torch.full((len(seq) + 1,), j, dtype=torch.long))
        views = codes1.unfold(0, WINDOW + 1, 1)
        xs.append(views[:, :WINDOW])
        ys.append(views[:, WINDOW])
    return fields, alphabet, torch.cat(xs), torch.cat(ys), torch.cat(context), codes(list(train), fields)


def inspect(net, fields, alphabet, dev):
    model = Emitter(dict(model=net.state_dict(), fields=fields, alphabet=alphabet))
    supported = [p for p in dev if all(token in group for token, group in zip(p, fields, strict=True))]
    totals = Counter(all=len(dev), supported=len(supported))
    seen = {s for s in alphabet}
    for j in range(0, len(supported), 64):
        batch = supported[j : j + 64]
        for plan, row in zip(batch, model.emit(batch), strict=True):
            target = dev[plan]
            exact = structural(row["answer"]) == structural(target)
            totals.update(
                lexical=int(set(lexical(target)) <= seen),
                completed=int(row["eos"]),
                parsed=int(bool(row["answer"]) and structural(row["answer"]) is not None),
                exact=int(exact),
            )
    return dict(totals)


def materials(train):
    data = json.dumps(list(train.items()), ensure_ascii=False, sort_keys=True).encode()
    return dict(
        count=len(train),
        sha256=hashlib.sha256(data).hexdigest(),
        files={k: digest(ROOT / k) for k in FILES},
    )


def fit(name="order_tokens", epochs=34):
    if not name.isalnum() and name != "order_tokens":
        raise ValueError("invalid name")
    path = STORE / (name + ".pt")
    report = ROOT / "results" / (name + "_training.json")
    if path.exists() or report.exists():
        raise FileExistsError(name)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.manual_seed(SEED)
    train, dev = corpus()
    fields, alphabet, x, y, g, plans = inventory(train)
    print("data", len(train), len(dev), len(y), len(alphabet), [len(f) for f in fields], flush=True)
    net = NextToken(2 + len(alphabet), fields)
    opt = torch.optim.AdamW(net.parameters(), lr=0.0023, weight_decay=0.002, foreach=False)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs, eta_min=0.00012)
    steps = []
    for epoch in range(epochs):
        total = bad = 0
        for idx in torch.randperm(len(y)).split(448):
            ids, back = torch.unique(g[idx], return_inverse=True)
            pred = net(x[idx], net.condition(plans[ids])[back])
            err = F.cross_entropy(pred, y[idx], reduction="none")
            # Sharp mistakes at decision points otherwise vanish into boilerplate.
            loss = (err * (0.35 + err.detach().clamp(max=3))).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1, error_if_nonfinite=True)
            opt.step()
            total += float(err.detach().sum())
            bad += int((pred.detach().argmax(1) != y[idx]).sum())
        schedule.step()
        steps.append(dict(epoch=epoch + 1, loss=round(total / len(y), 7), errors=bad))
        print(steps[-1], flush=True)
    meta = dict(
        training=materials(train),
        seed=SEED,
        parameters=sum(q.numel() for q in net.parameters()),
        steps=steps,
        tokens=len(y),
        symbols=len(alphabet),
        source_forms=len(set(train.values())),
        scope="Generated by learned next-token decisions. All members of a value-erased AST family stay on one side. Validation includes unexpressible labels and unseen vocabulary.",
    )
    with path.open("xb") as fd:
        torch.save(dict(model=net.state_dict(), fields=fields, alphabet=alphabet, meta=meta), fd)
    val = inspect(net, fields, alphabet, dev)
    report.write_text(
        json.dumps(dict(meta, sha256=digest(path), validation=val), indent=2) + "\n", encoding="utf8"
    )
    print("complete", val, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--name", default="order_tokens")
    p.add_argument("--epochs", type=int, default=34)
    fit(**vars(p.parse_args()))

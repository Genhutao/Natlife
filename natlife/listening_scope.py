"""Transfer quoted versus addressed retractions to the existing span model."""

import argparse
import json
import math
from collections import Counter
from hashlib import sha256
from itertools import islice
from random import Random
from time import monotonic

import torch

from .conversation_transfer import DEPS, OUTER, outer
from .listening_revision import scope_stream
from .utterance_scope import LIMIT, ROOT, SCHEMA, UtteranceScope
from .utterance_scope_cases import development, holdout
from .utterance_scope_eval import fingerprint, metrics, normalized
from .utterance_scope_train import digest, objective, update
from .utterance_transfer_audit import check_training, extra
from .utterance_transfer_fit import extend

TAG = "utterance_scope_v5"
SEED = 834117
SOURCES = (*DEPS, "listening_revision", "listening_course", "listening_scope")


def data(seed):
    r = Random(seed)
    new = scope_stream(seed + 2)
    old = outer(seed + 3)
    while True:
        row = next(new if r.random() < 0.23 else old)
        if len(row.text) <= LIMIT:
            yield row


def blocks(seed):
    stream = data(seed)
    r = Random(seed + 4)
    while True:
        small = sorted(islice(stream, 160), key=lambda row: len(row.text))
        for i in r.sample(range(5), 5):
            yield small[32 * i : 32 * (i + 1)]


def sources():
    return {s + ".py": digest(ROOT / (s + ".py")) for s in SOURCES}


def files(tag):
    return ROOT / "adapters" / (tag + ".pt"), ROOT / "results" / (tag + "_train.json")


def verified(tag):
    path, log = files(tag)
    meta = json.loads(log.read_text("utf8"))
    if meta["steps"] != meta["requested_steps"] or meta["checkpoint"] != path.name:
        raise ValueError("invalid reader")
    return UtteranceScope.load(path, expected_sha256=meta["sha256"]), meta


def preservation(model, teacher, replay):
    """Keep the parent's soft distinctions on unrelated speech acts."""
    from torch.nn.functional import kl_div

    texts = [r.text for r in replay]
    ids = model.encode(texts)

    def logits(net, data):
        shape, acts, bounds = net(data)
        return shape, acts[ids.ne(0)], bounds.transpose(1, 2)

    with torch.no_grad():
        old = logits(teacher, teacher.encode(texts))
    model.eval()
    try:
        out = logits(model, ids)
        tau = 1.65
        return sum(
            kl_div((x / tau).log_softmax(-1), (y / tau).softmax(-1), reduction="batchmean") * tau**2
            for x, y in zip(out, old, strict=True)
        )
    finally:
        model.train()


def train(steps, tag):
    dst, report = files(tag)
    anchor = tag != TAG
    if steps < 1 or dst.exists() or report.exists():
        raise ValueError("bad run")
    deps = sources()
    parent, _ = verified(OUTER)
    torch.manual_seed(SEED)
    net = extend(parent.model, {c for x in islice(data(SEED), 20000) for c in x.text}).train()
    params = [x for x in net.parameters() if x.requires_grad]
    opt = torch.optim.AdamW(params, lr=0.00042, weight_decay=0.008)
    h = sha256()
    counts = Counter()
    samples = blocks(SEED)
    prior = (x for x in outer(SEED + 11) if len(x.text) <= LIMIT)
    replay_hash = sha256()
    history = []
    begin = monotonic()
    for i in range(1, steps + 1):
        rows = next(samples)
        counts.update(r.kind for r in rows)
        update(h, rows)
        opt.param_groups[0]["lr"] = (0.000035 + 0.00017 * (1 + math.cos(math.pi * i / steps))) * min(
            1.0, 0.32 + i / 46
        )
        opt.zero_grad(set_to_none=True)
        if anchor:
            opt.param_groups[0]["lr"] *= 0.56
        loss = objective(net, rows)
        if anchor:
            replay = list(islice(prior, 14))
            update(replay_hash, replay)
            loss = loss + 0.58 * preservation(net, parent.model, replay)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
        opt.step()
        if i % 200 == 0 or i == steps:
            history.append(
                dict(step=i, loss=round(float(loss.detach()), 5), seconds=round(monotonic() - begin, 2))
            )
            print(tag, history[-1], flush=True)
    if deps != sources() or digest(files(OUTER)[0]) != parent.sha256:
        raise ValueError("drift")
    with dst.open("xb") as f:
        torch.save(
            dict(schema=SCHEMA, vocab=net.vocab, model=net.state_dict(), history_sha256=h.hexdigest()), f
        )
    meta = dict(
        seed=SEED,
        requested_steps=steps,
        steps=steps,
        replay_sha256=replay_hash.hexdigest() if anchor else None,
        rows=32 * steps,
        batch=32,
        row_sha256=h.hexdigest(),
        counts=counts,
        checkpoint=dst.name,
        sha256=digest(dst),
        parent=OUTER,
        parent_sha256=parent.sha256,
        parameters=sum(p.numel() for p in params),
        sources_sha256=deps,
        history=history,
    )
    with report.open("x", encoding="utf8") as f:
        json.dump(meta, f, indent=2)
        f.write("\n")


def audit(tag):
    net, meta = verified(tag)
    parent, _ = verified(OUTER)
    if meta["parent_sha256"] != parent.sha256 or meta["sources_sha256"] != sources():
        raise ValueError("source or parent changed")
    splits = {"development": development(), "regression": holdout(), "dialogue": extra()}
    surfaces = {normalized(c.text) for seq in splits.values() for c in seq}
    seen = check_training(meta, blocks(meta["seed"]), surfaces)
    if meta.get("replay_sha256"):
        prior = (x for x in outer(meta["seed"] + 11) if len(x.text) <= LIMIT)
        seen.update(
            check_training(
                dict(steps=meta["steps"], row_sha256=meta["replay_sha256"]),
                (list(islice(prior, 14)) for _ in range(meta["steps"])),
                surfaces,
            )
        )
    result = dict(
        normalized_overlap=len(seen),
        unique=len(surfaces),
        splits={k: fingerprint(v) for k, v in splits.items()},
        checkpoints={},
    )
    for reader, key in ((parent, OUTER), (net, tag)):
        result["checkpoints"][key] = dict(sha256=reader.sha256)
        for name, split in splits.items():
            v = metrics(split, reader.read_many([c.text for c in split]))
            result["checkpoints"][key][name] = v
            print(key, name, v["counts"], flush=True)
    with (ROOT / "results" / (tag + "_eval.json")).open("x", encoding="utf8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
        f.write("\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=int, default=1600)
    p.add_argument("--audit-only", action="store_true")
    p.add_argument("--anchor", action="store_true")
    args = p.parse_args()
    name = "utterance_scope_v6" if args.anchor else TAG
    torch.set_num_threads(1)
    if not args.audit_only:
        train(args.steps, name)
    audit(name)

"""Continue the scope encoder, retaining the original character numbering and all other weights."""

import json
import math
from collections import Counter
from hashlib import sha256
from itertools import islice
from random import Random
from time import monotonic

import torch

from .utterance_scope import ROOT, SCHEMA, ScopeNet, UtteranceScope
from .utterance_scope_train import BLOCK, SOURCES, digest, objective, update
from .utterance_transfer import stream

TAG = "utterance_scope_v3"
PARENT = "utterance_scope_v2"
SEED = 530713
STEPS = 2600
BATCH = 40
VOCAB_ROWS = 24000
FILES = (*SOURCES, "utterance_scope_contrasts", "utterance_transfer", "utterance_transfer_fit")


def data(seed=SEED, batch=BATCH):
    s = stream(seed)
    r = Random(seed + 3)
    while True:
        bucket = sorted(islice(s, batch * BLOCK), key=lambda ex: len(ex.text))
        order = list(range(BLOCK))
        r.shuffle(order)
        for n in order:
            yield bucket[n * batch : (n + 1) * batch]


def extend(model, chars):
    vocab = model.vocab + "".join(sorted(set(chars).difference(model.vocab)))
    new = ScopeNet(vocab)
    state = model.state_dict()
    emb = new.embed.weight.detach().clone()
    emb[: len(state["embed.weight"])].copy_(state["embed.weight"])
    state["embed.weight"] = emb
    new.load_state_dict(state)
    return new


def train():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.manual_seed(SEED)
    path = ROOT / "adapters" / (TAG + ".pt")
    report = ROOT / "results" / (TAG + "_train.json")
    if path.exists() or report.exists():
        raise FileExistsError("preserve existing training run")
    deps = {s + ".py": digest(ROOT / (s + ".py")) for s in FILES}
    base = json.loads((ROOT / "results" / (PARENT + "_train.json")).read_text("utf8"))
    parent = UtteranceScope.load(PARENT, expected_sha256=base["sha256"])
    chars = {c for ex in islice(stream(SEED), VOCAB_ROWS) for c in ex.text}
    model = extend(parent.model, chars)
    opt = torch.optim.AdamW(model.parameters(), lr=0.001)
    it = data()
    counts = Counter()
    history = []
    h = sha256()
    start = monotonic()
    total = 0
    for i in range(1, STEPS + 1):
        block = next(it)
        update(h, block)
        counts.update(ex.shape for ex in block)
        opt.param_groups[0]["lr"] = (0.00013 + 0.00054 * (1 + math.cos(math.pi * i / STEPS))) * min(
            1, 0.25 + i / 90
        )
        opt.zero_grad(set_to_none=True)
        loss = objective(model, block)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        total += loss.detach().item()
        if not i % 200:
            history.append(
                dict(step=i, loss=round(total / 200, 6), elapsed=round(monotonic() - start, 2))
            )
            print(history[-1], flush=True)
            total = 0
    if deps != {s + ".py": digest(ROOT / (s + ".py")) for s in FILES}:
        raise RuntimeError("sources changed")
    tmp = path.with_suffix(".tmp")
    torch.save(
        dict(
            schema=SCHEMA,
            model=model.state_dict(),
            vocab=model.vocab,
            seed=SEED,
            step=i,
            batch=BATCH,
            row_sha256=h.hexdigest(),
        ),
        tmp,
    )
    tmp.replace(path)
    record = dict(
        version="v3",
        parent=PARENT,
        parent_sha256=parent.sha256,
        seed=SEED,
        steps=i,
        requested_steps=STEPS,
        batch=BATCH,
        rows=BATCH * i,
        block=BLOCK,
        vocab_rows=VOCAB_ROWS,
        characters=len(model.vocab),
        shapes=counts,
        row_sha256=h.hexdigest(),
        checkpoint=path.name,
        sha256=digest(path),
        parameters=sum(p.numel() for p in model.parameters()),
        sources_sha256=deps,
        torch=str(torch.__version__),
        threads=torch.get_num_threads(),
        device="cpu",
        history=history,
    )
    report.write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n", "utf8")


if __name__ == "__main__":
    train()

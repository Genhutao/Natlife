"""Train a one-event neural writer and reader without consulting the evaluation arms."""

import json
from hashlib import sha256
from pathlib import Path
from random import Random

import torch
from torch.nn import functional as F

from .concept_train import ROOT
from .continual import digest
from .native_binding import FIELDS, NAME, ROLES, SLOTS, SPANS, Binder
from .native_binding_lessons import annotated, initial, synthetic
from .reading_replay import norm
from .timeline import batch_text


def evaluate(net, examples):
    net.eval()
    right = 0
    with torch.inference_mode():
        for off in range(0, len(examples), 48):
            texts, gold = zip(*examples[off : off + 48], strict=True)
            logits = net(batch_text(texts)[0])
            pred = torch.cat((logits[0].argmax(1)[:, None], logits[1].argmax(2), logits[2].argmax(2)), 1)
            right += int((pred == torch.tensor(gold)).all(1).sum())
    net.train()
    return dict(hit=right, total=len(examples))


def train(steps=5000, seed=607153):
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    r = Random(seed)
    test_rng = Random(seed + 1)
    path = ROOT / "adapters" / (NAME + ".pt")
    if path.exists():
        raise FileExistsError(path)
    model = Binder()
    opt = torch.optim.AdamW(model.parameters(), lr=0.0018, weight_decay=0.008, foreach=False)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=0.00009)
    test = [annotated(s) for _ in range(512) for s in synthetic(test_rng)]
    test_ids = {norm(t) for t, _ in test}
    seen = set()
    n = correct = index = 0
    log = []
    for step in range(1, steps + 1):
        rows = []
        while len(rows) < 40:
            if r.randrange(3):
                event, query = synthetic(r)
            else:
                event, query = initial(index, seed)
                index += 1
            # Some legitimate questions are shared across the corpus.
            for raw in (event, query):
                if norm(raw[0]) not in test_ids:
                    rows.append(annotated(raw))
                    if len(rows) == 40:
                        break
        texts, gold = zip(*rows, strict=True)
        seen.update(sha256(norm(t).encode()).hexdigest() for t in texts)
        labels = torch.tensor(gold)
        inp = batch_text(texts)[0]
        inp.masked_fill_((torch.rand(inp.shape) < 0.024) & (inp >= 8), 3)
        mode, kind, spans = model(inp)
        loss = F.cross_entropy(mode, labels[:, 0]) + F.cross_entropy(
            kind.flatten(0, 1), labels[:, 1:3].flatten()
        )
        loss += 3 * F.cross_entropy(spans.flatten(0, 1), labels[:, 3:].flatten())
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1, error_if_nonfinite=True)
        opt.step()
        sched.step()
        pred = torch.cat([mode.argmax(1)[:, None], kind.argmax(2), spans.argmax(2)], 1)
        correct += int((pred == labels).all(-1).sum())
        n += len(rows)
        if step % 250 == 0 or step in (1, steps):
            result = dict(step=step, hit=correct, n=n, loss=round(float(loss.detach()), 6))
            if step % 1000 == 0 or step == steps:
                result["synthetic"] = evaluate(model, test)
            log.append(result)
            print(result, flush=True)
            n = correct = 0
    meta = dict(
        name=NAME,
        steps=steps,
        batch_size=40,
        seed=seed,
        seen=len(seen),
        parameter_count=sum(p.numel() for p in model.parameters()),
        ledger=sha256("".join(sorted(seen)).encode()).hexdigest(),
        sources={
            p.name: digest(p)
            for p in (
                Path(__file__),
                ROOT / "native_binding.py",
                ROOT / "native_binding_lessons.py",
                ROOT / "native_encounter.py",
                ROOT / "timeline.py",
                ROOT / "affective_memory.py",
            )
        },
        log=log,
    )
    with path.open("xb") as f:
        torch.save(
            dict(
                model=model.state_dict(),
                layout=(ROLES, FIELDS, SLOTS, SPANS),
                examples=sorted(seen),
                meta=meta,
            ),
            f,
        )
    (ROOT / "results" / ("train_" + NAME + ".json")).write_text(
        json.dumps(dict(meta, sha256=digest(path)), indent=2) + "\n", encoding="utf8"
    )


if __name__ == "__main__":
    train()

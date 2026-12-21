"""Topic and focus supervision. Check for accidentally disconnected gradient paths."""

import json
import time
from random import Random

import torch
from torch.nn import functional as F

from .concept_train import ROOT
from .continual import digest
from .neural_dialogue import restore
from .orientation import REFERENTS, TOPICS, Orientation
from .orientation_lessons import sample
from .timeline import batch_text


def train(steps=14500):
    seed = 141671
    rng = Random(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(2)
    model = Orientation()
    old = restore("n1_felt")["model"]
    new = model.state_dict()
    copied = {k: v for k, v in old.items() if k in new and v.shape == new[k].shape}
    model.load_state_dict(copied, strict=False)
    params = [p for p in model.parameters() if p.requires_grad]
    prior = [p for k, p in model.named_parameters() if k in copied and p.requires_grad]
    head = [p for k, p in model.named_parameters() if k not in copied and p.requires_grad]
    opt = torch.optim.AdamW(
        [dict(params=prior, lr=0.00046), dict(params=head, lr=0.0017)], weight_decay=0.008
    )
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, 0.00005)
    start = time.monotonic()
    report = dict(
        seed=seed,
        steps=steps,
        batch=32,
        parent=digest(ROOT / "adapters/n1_felt.pt"),
        training={
            k: digest(ROOT / (k + ".py"))
            for k in (
                "orientation",
                "orientation_train",
                "orientation_lessons",
                "sprout_reference",
                "sprout_lessons",
            )
        },
        log=[],
    )
    path = ROOT / "adapters/n1_orientation.pt"
    for i in range(1, steps + 1):
        lines, acts, refs = zip(*(sample(rng) for _ in range(32)), strict=True)
        ids, lens = batch_text(lines)
        ids.masked_fill_((torch.rand(ids.shape) < 0.015) & (ids >= 8), 3)
        gold = torch.tensor([TOPICS.index(x) for x in acts])
        target = torch.tensor([REFERENTS.index(x) for x in refs])
        a, b, aux = model(ids, lens)
        loss = (
            F.cross_entropy(a, gold, label_smoothing=0.025)
            + 0.75 * F.cross_entropy(b, target, label_smoothing=0.01)
            + 0.002 * aux
        )
        opt.zero_grad(set_to_none=True)
        loss.backward()
        if i == 1:
            report["connected"] = sum(x.numel() for x in params if x.grad is not None)
            report["unconnected"] = [
                k for k, x in model.named_parameters() if x.requires_grad and x.grad is None
            ]
        torch.nn.utils.clip_grad_norm_(params, 1.35, error_if_nonfinite=True)
        opt.step()
        sch.step()
        if i == 1 or i % 500 == 0 or i == steps:
            row = dict(
                step=i,
                loss=round(float(loss.detach()), 5),
                topic=int((a.argmax(-1) == gold).sum()),
                referred=int((b.argmax(-1) == target).sum()),
                elapsed=round(time.monotonic() - start, 1),
            )
            print(row, flush=True)
            report["log"].append(row)
            tmp = path.with_suffix(".tmp")
            torch.save(dict(model=model.state_dict(), labels=(TOPICS, REFERENTS)), tmp)
            tmp.replace(path.with_suffix(".progress") if i != steps else path)
    report["sha256"] = digest(path)
    (ROOT / "results/train_n1_orientation.json").write_text(
        json.dumps(report, indent=2), encoding="utf8"
    )


if __name__ == "__main__":
    train()

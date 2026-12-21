"""Learn mixture weights solely on generated training streams, keeping three source memories frozen."""

import argparse
import json
import time
from random import Random

import torch
from torch.nn import functional as F

from .anchor_train import exercises
from .committee_model import FORMS, READERS, Committee
from .concept_train import ROOT
from .continual import digest
from .everyday_train import curriculum
from .exchange_train import samples
from .fact_model import LENGTH, OUTCOMES
from .fact_train import batch
from .neural_dialogue import restore


def objectives(pred, y, pos, size, forms):
    def ce(logits, targets):
        selected = targets >= 0
        values = F.cross_entropy(
            logits.flatten(0, 1), targets.flatten(), reduction="none", ignore_index=-1
        )
        return values.sum() / selected.sum().clamp_min(1)

    matches = pred.length.gather(
        2, pos.clamp_min(0)[:, :, None, None].expand(-1, -1, 1, LENGTH)
    ).squeeze(2)
    loss = (
        F.cross_entropy(pred.kind, y)
        + ce(pred.start, pos)
        + 0.65 * ce(matches, size)
        + 0.58 * F.cross_entropy(pred.form, forms)
    )
    return loss, dict(
        answers=int(((pred.start.argmax(-1) == pos) | (pos < 0)).all(1).sum()),
        used=pred.weights.mean((0, 1)).detach().tolist(),
    )


def train(steps=26400, threads=2, resume=False):
    seed = 400291
    rng = Random(seed)
    torch.set_num_threads(threads)
    torch.manual_seed(seed)
    net = Committee()
    parents = {}
    for member, name in zip(net.members, READERS, strict=True):
        checksum = digest(ROOT / f"adapters/{name}.pt")
        if (
            checksum
            != json.loads((ROOT / f"results/train_{name}.json").read_text(encoding="utf8"))["sha256"]
        ):
            raise ValueError(name)
        member.load_state_dict(restore(name)["model"])
        parents[name] = checksum
        member.eval()
    updated = [p for p in net.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(updated, lr=0.00055, weight_decay=0.009)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=0.000045)
    start = time.monotonic()
    meta = dict(
        steps=steps,
        threads=threads,
        seed=seed,
        parents=parents,
        parameters=sum(p.numel() for p in net.parameters()),
        trainable=sum(p.numel() for p in updated),
        sources={
            name: digest(ROOT / (name + ".py"))
            for name in (
                "committee_model",
                "committee_train",
                "everyday_train",
                "exchange_train",
                "anchor_train",
            )
        },
        log=[],
    )
    path = ROOT / "adapters/n1_committee.pt"
    temp = path.with_suffix(".pending")
    snap = path.with_suffix(".resume")
    first = 1
    if resume:
        state = torch.load(snap, weights_only=True, map_location="cpu")
        if any(v != state["meta"][k] for k, v in meta.items() if k != "log"):
            raise ValueError("training changed")
        meta = state["meta"]
        net.load_state_dict(state["weights"])
        opt.load_state_dict(state["opt"])
        sch.load_state_dict(state["sch"])
        rng.setstate(state["rng"])
        torch.set_rng_state(state["random"])
        first = meta["log"][-1]["step"] + 1
        start -= meta["log"][-1]["elapsed"]
    for step in range(first, steps + 1):
        # Mix source distributions within batches. No learned predictions are used for supervision.
        rows = []
        for _ in range(3):
            get = rng.choices((curriculum, samples, exercises), weights=(0.52, 0.30, 0.18))[0]
            part, _ = get(rng, 5)
            rows.extend(part)
        x, q, lag, y, pos, size = batch(rows)
        forms = torch.tensor([FORMS.index(getattr(r, "answer_as", "plain")) for r in rows])
        # Rare name variation and removal of weak question tokens.
        drop = torch.rand(q.shape) < 0.019
        q.masked_fill_(drop & (q >= 8), 3)
        opt.zero_grad(set_to_none=True)
        out = net(x, q, lag)
        loss, info = objectives(out, y, pos, size, forms)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(updated, 1.6, error_if_nonfinite=True)
        opt.step()
        sch.step()
        if step % 400 == 0 or step in (1, steps):
            item = dict(
                step=step,
                elapsed=round(time.monotonic() - start, 1),
                loss=round(float(loss.detach()), 5),
                trials=len(rows),
                **info,
            )
            print(item, flush=True)
            meta["log"].append(item)
            torch.save(
                dict(
                    weights=net.state_dict(),
                    opt=opt.state_dict(),
                    sch=sch.state_dict(),
                    rng=rng.getstate(),
                    random=torch.get_rng_state(),
                    meta=meta,
                ),
                temp,
            )
            temp.replace(snap)
    torch.save(
        dict(model=net.state_dict(), outcomes=OUTCOMES, length=LENGTH, readers=READERS, forms=FORMS),
        temp,
    )
    temp.replace(path)
    meta["sha256"] = digest(path)
    (ROOT / "results/train_n1_committee.json").write_text(json.dumps(meta, indent=2), encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=26400)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--resume", action="store_true")
    train(**vars(parser.parse_args()))

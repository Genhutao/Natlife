"""Rank-elastic Adhara training. Only answer tokens contribute to loss."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import time
from pathlib import Path

import torch
from torch.nn import functional as F

from .adhara_lora import attach_lora, save_lora
from .distill import ROOT, messages_to_prompt_ids


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


@torch.no_grad()
def grow_from(model, path, rank, alpha):
    """Preserve the original delta exactly at initialization, including scaling."""
    if rank < 1 or alpha <= 0:
        raise ValueError("invalid rank or alpha")
    params = attach_lora(model, r=rank, alpha=alpha)
    if path is None:
        return params
    old = torch.load(path, map_location="cpu", weights_only=True)
    r = old["r"]
    if r > rank:
        raise ValueError("shrinking requires explicit compression")
    state = old["state_dict"]
    named = dict(model.named_parameters())
    for name, value in state.items():
        if name.endswith(".A") and name[:-1] + "B" in state:
            named[name][:r].copy_(value)
        elif name.endswith(".B") and name[:-1] + "A" in state:
            named[name][:, :r].copy_(value * ((old["alpha"] / r) / (alpha / rank)))
        else:
            raise ValueError(f"unpaired adapter tensor {name}")
    return params


def answer_loss(model, batch, pad, *, contrast=0.0):
    # Right padding cannot affect the causal prefix. Skip the large vocabulary
    # projection on the prompt and padding. Predict the first answer from AI_ID.
    inputs = [torch.tensor(p + t[:-1]) for p, t in batch]
    ids = torch.nn.utils.rnn.pad_sequence(inputs, batch_first=True, padding_value=pad)
    row = torch.arange(len(batch)).repeat_interleave(torch.tensor([len(t) for _, t in batch]))
    col = torch.cat([torch.arange(len(p) - 1, len(p) - 1 + len(t)) for p, t in batch])
    target = torch.tensor([v for _, t in batch for v in t])
    hook = model.lm_head.register_forward_pre_hook(lambda _, xs: (xs[0][row, col],))
    try:
        logits = model(ids, use_live_memory=False)["logits"]
    finally:
        hook.remove()
    loss = F.cross_entropy(logits, target, reduction="none")
    answer = torch.stack([v.mean() for v in loss.split([len(t) for _, t in batch])]).mean()
    if not contrast:
        return answer
    # The histories are counterfactual twins. Only contrast at the first
    # different token, before either answer reveals which side it belongs to.
    if len(batch) != 2 or contrast < 0:
        raise ValueError("expected a single contrast pair")
    (_, a), (_, b) = batch
    for j, (x, y) in enumerate(zip(a, b)):
        if x != y:
            rival = torch.stack(
                (logits[j, y] - logits[j, x], logits[len(a) + j, x] - logits[len(a) + j, y])
            )
            return answer + contrast * F.softplus(rival + 0.5).mean()
    raise ValueError("contrast requires different targets")


def fit(
    data,
    out,
    *,
    parent=None,
    rank=24,
    epochs=2,
    lr=8e-5,
    batch_size=4,
    seed=27,
    threads=6,
    checkpoint=False,
    interrupted=None,
    recovery_interval=0,
    contrast=0.0,
):
    from fusion.frozen import FrozenAdhara

    torch.manual_seed(seed)
    fw = FrozenAdhara(threads=threads).load()
    from neural.tokenizer import EOS_ID, PAD_ID

    params = grow_from(fw.model, parent, rank, 2 * rank)
    rows = [json.loads(s) for s in Path(data).read_text(encoding="utf8").splitlines() if s.strip()]
    pairs = [
        (
            messages_to_prompt_ids(fw.tokenizer, r["messages"]),
            fw.tokenizer.encode(r["target"], allow_special=False) + [EOS_ID],
        )
        for r in rows
    ]
    if not pairs or min(epochs, batch_size) < 1:
        raise ValueError("empty training run")
    fw.model.gradient_checkpointing = False
    fw.model.train()
    opt = torch.optim.AdamW(params, lr=lr)
    start = time.monotonic()
    history = []
    meta = dict(
        data=str(data),
        data_sha256=digest(data),
        parent=str(parent) if parent else None,
        parent_sha256=digest(parent) if parent else None,
        rows=len(rows),
        seed=seed,
        rank=rank,
        alpha=rank * 2,
        batch=batch_size,
        lr=lr,
        threads=threads,
        trainable=sum(p.numel() for p in params),
        modules=len(params) // 2,
    )
    if contrast:
        if batch_size != 2 or contrast < 0 or epochs != 1:
            raise ValueError("contrast requires one epoch and paired batches")
        from .choice_train import group_pairs

        grouped, pairs = group_pairs(rows, pairs)
        meta.update(contrast=contrast, contrasted_batches=len(grouped))
    print(meta, flush=True)
    steps = 0
    if recovery_interval and (epochs != 1 or recovery_interval < 1):
        raise ValueError("step recovery requires one epoch and a positive interval")
    recovery = Path(out).with_suffix(".recovery.pt")
    spec = dict(meta)
    carried = []
    elapsed = 0.0
    if recovery_interval and recovery.exists():
        ck = torch.load(recovery, map_location="cpu", weights_only=True)
        if ck["spec"] != spec:
            raise ValueError("incompatible training recovery")
        carried = ck["losses"]
        steps = len(carried)
        # Every contrasted pair fills one batch. The remaining examples
        # can have a partial last batch. Include both in the cursor bound.
        if not 0 < steps < (len(rows) + batch_size - 1) // batch_size:
            raise ValueError("invalid recovery cursor")
        with torch.no_grad():
            for p, saved in zip(params, ck["params"], strict=True):
                if p.shape != saved.shape or p.dtype != saved.dtype:
                    raise ValueError("wrong training tensor")
                p.copy_(saved)
        opt.load_state_dict(ck["opt"])
        torch.set_rng_state(ck["rng"])
        elapsed = ck["elapsed"]
        del ck
        print("recovered", steps, flush=True)
    for epoch in range(epochs):
        rng = random.Random(seed + epoch)
        rng.shuffle(pairs)
        pairs.sort(key=lambda pair: (len(pair[0]) + len(pair[1])) // 24)
        batches = [pairs[i : i + batch_size] for i in range(0, len(pairs), batch_size)]
        schedule = [(group, 0.0) for group in batches]
        if contrast:
            schedule.extend((group, contrast) for group in grouped)
        rng.shuffle(schedule)
        losses = list(carried)
        for batch, strength in schedule[len(carried) :]:
            if interrupted is not None and interrupted():
                raise InterruptedError("training preempted")
            opt.zero_grad(set_to_none=True)
            loss = answer_loss(fw.model, batch, PAD_ID, contrast=strength)
            loss.backward()
            grad = torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
            opt.step()
            losses.append(float(loss.detach()))
            steps += 1
            if recovery_interval and steps % recovery_interval == 0 and steps < len(schedule):
                temp = recovery.with_suffix(".writing")
                torch.save(
                    dict(
                        spec=spec,
                        losses=losses,
                        params=[p.detach() for p in params],
                        opt=opt.state_dict(),
                        rng=torch.get_rng_state(),
                        elapsed=elapsed + time.monotonic() - start,
                    ),
                    temp,
                )
                temp.replace(recovery)
            if steps % 10 == 0 or steps == 1:
                print(
                    f"epoch {epoch + 1} step {steps} mean {sum(losses) / len(losses):.4f} "
                    f"grad {float(grad):.2f} elapsed {time.monotonic() - start:.1f}",
                    flush=True,
                )
        history.append(round(sum(losses) / len(losses), 6))
        meta.update(
            epochs=epoch + 1,
            steps=steps,
            mean_batch_losses=history,
            elapsed=round(elapsed + time.monotonic() - start, 2),
            with_gradient=sum(p.numel() for p in params if p.grad is not None),
        )
        if checkpoint or epoch + 1 == epochs:
            dest = out if epoch + 1 == epochs else out.with_suffix(f".e{epoch + 1}.pt")
            tmp = dest.with_suffix(".partial")
            save_lora(fw.model, tmp, r=rank, alpha=2 * rank, meta=meta)
            tmp.replace(dest)
    return dict(meta, output=str(out), sha256=digest(out))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("data", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--parent", type=Path)
    parser.add_argument("--rank", type=int, default=24)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--lr", type=float, default=8e-5)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--seed", type=int, default=27)
    metrics = fit(**vars(parser.parse_args()), checkpoint=True)
    (ROOT / "natlife/results" / ("train_" + Path(metrics["output"]).stem + ".json")).write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf8"
    )
    print(metrics)

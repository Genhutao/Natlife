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


def answer_loss(model, batch, pad):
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
    return torch.stack([v.mean() for v in loss.split([len(t) for _, t in batch])]).mean()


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
):
    from fusion.frozen import FrozenAdhara

    torch.manual_seed(seed)
    fw = FrozenAdhara(threads=threads).load()
    from neural.tokenizer import PAD_ID, EOS_ID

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
    print(meta, flush=True)
    steps = 0
    for epoch in range(epochs):
        rng = random.Random(seed + epoch)
        rng.shuffle(pairs)
        pairs.sort(key=lambda pair: (len(pair[0]) + len(pair[1])) // 24)
        batches = [pairs[i : i + batch_size] for i in range(0, len(pairs), batch_size)]
        rng.shuffle(batches)
        losses = []
        for batch in batches:
            if interrupted is not None and interrupted():
                raise InterruptedError("training preempted")
            opt.zero_grad(set_to_none=True)
            loss = answer_loss(fw.model, batch, PAD_ID)
            loss.backward()
            grad = torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
            opt.step()
            losses.append(float(loss.detach()))
            steps += 1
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
            elapsed=round(time.monotonic() - start, 2),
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

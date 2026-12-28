"""Paper-adapted small LoRA consolidation for verified personal corrections.

This is the personal-experience counterpart of the large code trainer. It uses
one hard-example cohort, linearly re-warms the learning rate, then cosine
re-decays while periodically reconciling parameters with a Reptile anchor.
A preemption discards the candidate; no partially trained personal adapter is
published as active. Only explicitly verified corrections reach this module.
"""
from __future__ import annotations

import json
import random
import time
from pathlib import Path

import torch

from .adhara_lora import save_lora
from .consolidated_code_fit import anchor_params, lr_multiplier, reconcile
from .continual import answer_loss, digest, grow_from
from .distill import messages_to_prompt_ids


def fit(
    data, out, *, parent=None, rank=24, epochs=2, lr=8e-5, batch_size=4,
    seed=27, threads=6, interrupted=None, warmup=0.10, floor=0.10,
    meta_every=8, meta_rate=0.10,
):
    if min(rank, epochs, batch_size, meta_every) < 1 or lr <= 0 or threads < 1:
        raise ValueError("invalid consolidation options")
    if not 0 <= warmup < 1 or not 0 < floor <= 1 or not 0 <= meta_rate < 1:
        raise ValueError("invalid paper schedule")
    from fusion.frozen import FrozenAdhara

    torch.manual_seed(seed)
    fw = FrozenAdhara(threads=threads).load()
    from neural.tokenizer import EOS_ID, PAD_ID

    params = grow_from(fw.model, parent, rank, 2 * rank)
    rows = [json.loads(s) for s in Path(data).read_text(encoding="utf8").splitlines() if s.strip()]
    pairs = [
        (
            messages_to_prompt_ids(fw.tokenizer, row["messages"]),
            fw.tokenizer.encode(row["target"], allow_special=False) + [EOS_ID],
        )
        for row in rows
    ]
    if not pairs:
        raise ValueError("empty training run")
    per_epoch = (len(pairs) + batch_size - 1) // batch_size
    total_steps = epochs * per_epoch
    fw.model.gradient_checkpointing = False
    fw.model.train()
    opt = torch.optim.AdamW(params, lr=lr)
    anchor = anchor_params(params) if meta_rate else None
    start = time.monotonic()
    losses = []
    history = []
    steps = 0
    reconciliations = []
    meta = dict(
        data=str(data), data_sha256=digest(data),
        parent=str(parent) if parent else None, parent_sha256=digest(parent) if parent else None,
        rows=len(rows), seed=seed, rank=rank, alpha=rank * 2, batch=batch_size, lr=lr,
        threads=threads, trainable=sum(p.numel() for p in params), modules=len(params) // 2,
        paper_method=dict(lr_rewarm=True, lr_redecay=True, warmup=warmup, lr_floor=floor,
                          meta_reptile=bool(meta_rate), meta_every=meta_every, meta_rate=meta_rate,
                          contrast_pairs=False, recovery="preempt_and_discard"),
        planned_steps=total_steps,
    )
    print({k: v for k, v in meta.items() if k != "paper_method"}, flush=True)
    try:
        for epoch in range(epochs):
            rng = random.Random(seed + epoch)
            rng.shuffle(pairs)
            # Preserve continual.fit's length buckets to avoid padding cliffs.
            pairs.sort(key=lambda pair: (len(pair[0]) + len(pair[1])) // 24)
            batches = [pairs[i : i + batch_size] for i in range(0, len(pairs), batch_size)]
            epoch_losses = []
            for batch in batches:
                if interrupted is not None and interrupted():
                    raise InterruptedError("training preempted")
                steps += 1
                opt.zero_grad(set_to_none=True)
                opt.param_groups[0]["lr"] = lr * lr_multiplier(steps, total_steps, warmup, floor)
                loss = answer_loss(fw.model, batch, PAD_ID)
                loss.backward()
                grad = torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
                opt.step()
                value = float(loss.detach())
                if not torch.isfinite(torch.tensor(value)):
                    raise ValueError("nonfinite personal training loss")
                losses.append(value)
                epoch_losses.append(value)
                if meta_rate and steps % meta_every == 0:
                    distance = reconcile(params, anchor, meta_rate)
                    anchor = anchor_params(params)
                    reconciliations.append(dict(step=steps, rate=meta_rate,
                                               lr=opt.param_groups[0]["lr"], distance=distance))
                if steps % 10 == 0 or steps == 1:
                    print(f"epoch {epoch + 1} step {steps}/{total_steps} lr {opt.param_groups[0]['lr']:.10f} "
                          f"loss {value:.4f} grad {float(grad):.2f} elapsed {time.monotonic() - start:.1f}", flush=True)
            history.append(round(sum(epoch_losses) / len(epoch_losses), 6))
    except InterruptedError:
        if anchor is not None:
            anchor.clear()
        raise
    meta.update(
        epochs=epochs, steps=steps, mean_epoch_losses=history,
        mean_batch_loss=round(sum(losses) / len(losses), 6), elapsed=round(time.monotonic() - start, 2),
        with_gradient=sum(p.numel() for p in params if p.grad is not None),
        reconciliations=len(reconciliations),
        last_reconciliation=reconciliations[-1] if reconciliations else None,
    )
    tmp = Path(out).with_suffix(".partial")
    save_lora(fw.model, tmp, r=rank, alpha=2 * rank, meta=meta)
    tmp.replace(out)
    return dict(meta, output=str(out), sha256=digest(out))

"""Compare matched supervision before stepping a disposable Adhara2 LoRA.

The paired measurements take place on the same parameters before each
update. Neither the online memory nor a checkpoint is written.
"""

import argparse
import json
from pathlib import Path
from time import perf_counter

import torch

from .continual import answer_loss, digest, grow_from
from .distill import messages_to_prompt_ids
from .native_isolation import audit_base
from .scene_batch import merge, scene_loss
from .scene_capacity import ROOT, rows


def backward(model, pairs, packed, pad, shared):
    model.zero_grad(set_to_none=True)
    start = perf_counter()
    if shared:
        loss = scene_loss(model, [packed], pad)
        loss.backward()
        total = float(loss.detach())
    else:
        total = 0.0
        for i in range(0, len(pairs), 2):
            part = pairs[i : i + 2]
            loss = answer_loss(model, part, pad) * (len(part) / len(pairs))
            loss.backward()
            total += float(loss.detach())
    return dict(loss=total, seconds=perf_counter() - start)


def capture(params):
    return [p.grad.detach().clone() if p.grad is not None else None for p in params]


def relative(a, b):
    ref = diff = peak = 0.0
    for x, y in zip(a, b, strict=True):
        if (x is None) != (y is None):
            raise AssertionError("gradient participation mismatch")
        if x is not None:
            ref += float(x.square().sum())
            delta = x - y
            diff += float(delta.square().sum())
            peak = max(peak, float(delta.abs().max()))
    if not ref > 0:
        raise AssertionError("zero reference gradient")
    return (diff / ref) ** 0.5, peak


def compare(fw, pairs, params, opt, shared_first):
    from neural.tokenizer import PAD_ID

    packed = merge(pairs)
    result = dict(answers=len(pairs), targets=len(packed.targets), shared_length=len(packed.tokens))
    gradients = {}
    for shared in (shared_first, not shared_first):
        result["shared" if shared else "separate"] = backward(fw.model, pairs, packed, PAD_ID, shared)
        gradients[shared] = capture(params) if shared == shared_first else [p.grad for p in params]
    rel, peak = relative(gradients[False], gradients[True])
    gap = abs(result["shared"]["loss"] - result["separate"]["loss"])
    if not (gap < 1e-4 and rel < 1e-3):
        raise AssertionError((gap, rel, peak))
    for p, g in zip(params, gradients[True], strict=True):
        p.grad = g
    del gradients
    start = perf_counter()
    norm = torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
    before = [p.detach().clone() if p.grad is not None else None for p in params]
    opt.step()
    cost = perf_counter() - start
    _, delta = relative(before, [p.detach() if p.grad is not None else None for p in params])
    if not delta > 0:
        raise AssertionError("optimizer did not update the adapter")
    result.update(
        loss_gap=gap,
        relative_gradient_error=rel,
        max_gradient_error=peak,
        grad_norm=float(norm),
        max_parameter_change=delta,
        shared_update_and_copy_seconds=cost,
    )
    return result


def run(tag):
    from fusion.frozen import FrozenAdhara

    if not tag.isalnum():
        raise ValueError(tag)
    path = ROOT / "results" / ("scene_step_" + tag + ".json")
    if path.exists():
        raise FileExistsError(path)
    torch.manual_seed(7908)
    inventory, sample = rows()
    cfg = json.loads((ROOT / "results" / "train_studio192.json").read_text("utf8"))
    p = ROOT / "adapters" / "studio192.pt"
    if digest(p) != cfg["sha256"]:
        raise ValueError("adapter drift")
    fw = FrozenAdhara(threads=4).load()
    from neural.tokenizer import EOS_ID

    if fw.digest_before != cfg["base"]:
        raise ValueError("base drift")
    params = grow_from(fw.model, p, cfg["rank"], cfg["alpha"])
    if sum(t.numel() for t in params) != cfg["trainable"]:
        raise ValueError("wrong trainables")
    fw.model.gradient_checkpointing = False
    fw.model.eval()  # deterministic activations with autograd on
    before = audit_base(fw)
    lr = 7.5e-6
    opt = torch.optim.AdamW(params, lr=lr, foreach=False)
    results = {}
    for i, k in enumerate(("role", "history", "empathy", "nested", "coding", "evidence")):
        pairs = [
            (
                messages_to_prompt_ids(fw.tokenizer, r["messages"]),
                fw.tokenizer.encode(r["target"], allow_special=False) + [EOS_ID],
            )
            for r in sample[k]
        ]
        results[k] = compare(fw, pairs, params, opt, i % 2 == 1)
        print(k, results[k], flush=True)
    if audit_base(fw) != before:
        raise AssertionError("base or memory changed")
    report = dict(
        base=cfg["base"],
        adapter=cfg["sha256"],
        initial_frozen=before,
        trainable=cfg["trainable"],
        lr=lr,
        threads=4,
        torch=str(torch.__version__),
        results=results,
        checksums=inventory["checksums"],
        sources={
            s: digest(ROOT / s)
            for s in (
                "scene_batch.py",
                "scene_capacity.py",
                "continual.py",
                "native_isolation.py",
                Path(__file__).name,
            )
        },
        scope="Six matched checks with deterministic forward and autograd. Separate two-prefix microbatches accumulate gradients with the same answer mean as one shared scene. Only the shared gradients step disposable AdamW. Backward timings include forward, exclude optimizer and diagnostics. No validation of generalization.",
    )
    with path.open("x", encoding="utf8", newline="\n") as f:
        json.dump(report, f, indent=2, allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--tag", required=True)
    run(**vars(cli.parse_args()))

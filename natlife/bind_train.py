"""Align sparse N1 memory writes and train conflict-dependent revisions."""

import json
import random
import time
from dataclasses import asdict

import torch
from torch.nn import functional as F

from .concept_model import ConceptNatlife
from .concept_train import (
    CONFIG,
    MOODS,
    ROOT,
    Sample,
    batch,
    diverse,
    objective,
    tokens,
)
from .continual import digest
from .depth_train import depth_case
from .idle_train import episode
from .turn_curriculum import natural_sample


def align_loss(model, state, ids, align):
    # The curriculum knows the participants. At inference no entity spans are supplied.
    t, p, r, prev, a, b, update, old = zip(*align)
    index = torch.arange(len(t))
    loss = []
    for pos, words, vec in (
        (t, a, state.key),
        (p, a, state.key),
        (p, b, state.value),
        (r, b, state.key),
        (r, update, state.value),
        (prev, b, state.key),
        (prev, old, state.value),
    ):
        target = torch.tensor([tokens(w)[0] for w in words])
        seen = (ids[index, pos] == target[:, None]).any(1)
        cost = 1 - F.cosine_similarity(vec[index, pos], model.tok_emb(target))
        loss.append((cost * seen).sum() / seen.sum().clamp_min(1))
    # Consistent reliability between valid writes lets recency resolve ties.
    evidence = state.evidence[index, r]
    age = torch.arange(ids.size(1) - 1, -1, -1, dtype=state.key.dtype)
    revision = model.reconcile(state, F.normalize(state.key, dim=-1), age)
    # Within a pair, only the later report of the same participant supersedes the first.
    revision_loss = F.smooth_l1_loss(revision[index, prev], torch.full_like(evidence, -9))
    for pos in (p, r, t):
        revision_loss = revision_loss + F.smooth_l1_loss(
            revision[index, pos], torch.zeros_like(evidence)
        )
    return sum(loss) + 0.04 * evidence.var() + 0.18 * revision_loss


def train(steps=2800):
    from .concept_eval import load

    torch.set_num_threads(4)
    torch.manual_seed(263)
    rng = random.Random(263)
    parent = ROOT / "adapters" / "n1_signals.pt"
    old = ROOT / "adapters" / "n1_depth.pt"
    path = ROOT / "adapters" / "n1_bind.pt"
    model = ConceptNatlife(CONFIG, log_age=True, lexical=True, adaptive=True, conflict=True)
    missing, extra = model.load_state_dict(
        torch.load(parent, map_location="cpu", weights_only=True)["model"], strict=False
    )
    assert not extra and missing and all(k.startswith("interference.") for k in missing)
    model.tok_emb.requires_grad_(False)
    teacher = load(old).requires_grad_(False)
    opt = torch.optim.AdamW(
        [
            dict(params=model.interference.parameters(), lr=0.007),
            dict(
                params=[
                    p
                    for k, p in model.named_parameters()
                    if not k.startswith("interference.") and p.requires_grad
                ],
                lr=0.00018,
            ),
        ]
    )
    report = dict(
        seed=263,
        steps=steps,
        rows=steps * 24,
        parent_sha256=digest(parent),
        teacher_sha256=digest(old),
        parameters=model.total_parameter_count(),
        log=[],
    )
    start = time.perf_counter()
    for step in range(1, steps + 1):
        n = rng.choice([8, 9, 12, 16, 20])
        align = []
        samples = [
            episode(rng, n, stale=rng.random() < 0.15, varied=True, align=align)
            if i < 12
            else depth_case(rng, n)
            if i < 16
            else diverse(rng, n - 8)
            if i < 20
            else natural_sample(rng, n, Sample, MOODS, tokens, True)
            for i in range(24)
        ]
        x, l, q, ql = batch(samples)
        state = model.remember(x, l)
        out = model(q, ql, memory=state)
        loss, acc = objective(out, samples)
        loss = loss + 1.5 * align_loss(model, state, x, align)
        sl = slice(12, None)
        ref = teacher(q[sl], ql[sl], memory=teacher.remember(x[sl], l[sl]))
        for key in ("focus", "first", "second", "logits"):
            loss = loss + 0.23 * F.kl_div(
                out[key][sl].log_softmax(-1), ref[key].softmax(-1), reduction="batchmean"
            )
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1, error_if_nonfinite=True)
        opt.step()
        if step == 1 or step % 100 == 0:
            row = dict(
                step=step,
                loss=round(loss.item(), 4),
                accuracy=round(acc.item(), 3),
                elapsed=round(time.perf_counter() - start, 2),
            )
            report["log"].append(row)
            print(row, flush=True)
    torch.save(
        dict(
            config=asdict(CONFIG),
            model=model.state_dict(),
            mixed=True,
            natural=True,
            adaptive=True,
            conflict=True,
            steps=steps,
            seed=263,
        ),
        path,
    )
    report["sha256"] = digest(path)
    (ROOT / "results" / "train_n1_bind.json").write_text(json.dumps(report, indent=2), encoding="utf8")


if __name__ == "__main__":
    train()

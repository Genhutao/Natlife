"""Learn when to pivot from simulated partial associative reads.

No stored sentences, answer values, row ordinals or cue labels enter
training. The selected row is supervised only from exposed evidence.
"""

import argparse
import json
from pathlib import Path

import torch
from torch.nn import functional as F

from .concept_train import ROOT
from .continual import digest
from .refocus import ACTIONS, NAME, Refocus


def samples(b, n, c, verify=False):
    rand = torch.rand
    cues = rand(b, c) > 0.27
    cues[:, :2] = True
    # The prior estimates address accessibility, not whether an answer is true.
    prior = rand(b, c) * 0.9 + 0.05
    prefix = rand(b, 1)
    tried = (rand(b, c) < prefix) & cues
    sim = torch.randint(-1, 2, (b, n, c)).float()
    # Frequent near-matches, including a duplicate with one conflicting clue.
    sim[:, :4] = 1
    missing = (rand(b, 4) * c).long()
    sim[:, :4].scatter_(2, missing.unsqueeze(-1), torch.randint(-1, 1, (b, 4, 1)).float())
    available = rand(b, n) > 0.14
    # Stochastic missing, unique and ambiguous examples.
    mode = rand(b)
    sim[mode > 0.29, 0] = 1
    sim[mode > 0.73, 1] = 1
    available[mode > 0.29, 0] = True
    available[mode > 0.73, 1] = True
    # High address strength can still fail to bring a relevant event to mind.
    hits = (sim > 0.5) & (rand(b, n, c) < prior[:, None])
    visible = (hits & tried[:, None]).any(-1)
    target = visible & available & ((sim == 1) | ~cues[:, None]).all(-1)
    count = target.long().sum(-1)
    more = (cues & ~tried).any(-1)
    action = torch.zeros(b, dtype=torch.long)
    action[(count == 0) & ~more] = 2
    # The second policy undertakes a bounded verification pass even
    # for a plausible first answer. Two matches suffice to clarify.
    if verify:
        action[(count == 1) & ~more] = 1
    else:
        action[count == 1] = 1
    action[count >= 2] = 3
    # Try a promising *different* address after a dead end. Among unused
    # clues give preference to those that distinguish the visible impostors.
    clash = (visible[:, :, None] & (sim < 0)).any(1).float()
    utility = prior * (0.7 + 0.3 * clash)
    route = utility.masked_fill(~(cues & ~tried), -2).argmax(1)
    sim = sim * (0.9 + 0.1 * rand(b, n, c)) + (rand(b, n, c) - 0.5) * 0.06
    quality = available.float() * (0.88 + 0.12 * rand(b, n))
    return (cues, prior, tried, sim, quality, visible), (action, route, target)


def train(steps=5600, seed=714283, verify=False):
    name = NAME + "_checked" if verify else NAME
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    dst = ROOT / "adapters" / (name + ".pt")
    path = ROOT / "results" / ("train_" + name + ".json")
    if path.exists() or dst.exists():
        raise FileExistsError(dst)
    model = Refocus()
    opt = torch.optim.AdamW(model.parameters(), lr=0.003, foreach=False)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=0.0002)
    log = []
    totals = torch.zeros(5, dtype=torch.long)
    for step in range(1, steps + 1):
        x, (a, r, gold) = samples(128, 5 + step % 16, 2 + step % 5, verify)
        act, rank, fit = model(*x)
        vis = x[-1]
        k = a == 0
        lesson = (
            F.cross_entropy(act, a)
            + F.cross_entropy(rank[k], r[k], reduction="sum") / k.sum().clamp_min(1)
            + 2.5
            * F.binary_cross_entropy_with_logits(
                fit[vis], gold[vis].float(), pos_weight=fit.new_tensor(3.0), reduction="sum"
            )
            / vis.sum().clamp_min(1)
        )
        opt.zero_grad(set_to_none=True)
        lesson.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        sched.step()
        with torch.no_grad():
            totals += torch.tensor(
                [
                    (act.argmax(-1) == a).sum(),
                    len(a),
                    ((rank.argmax(1) == r) & k).sum(),
                    k.sum(),
                    ((fit > 0) != gold).sum(),
                ]
            )
        if step % 400 == 0:
            log.append(
                dict(
                    step=step,
                    action=int(totals[0]),
                    n=int(totals[1]),
                    route=int(totals[2]),
                    attempts=int(totals[3]),
                    classification_errors=int(totals[4]),
                    loss=round(float(lesson.detach()), 6),
                )
            )
            print(log[-1], flush=True)
            totals.zero_()
    meta = dict(
        verify=verify,
        seed=seed,
        steps=steps,
        batch=128,
        log=log,
        parameters=sum(x.numel() for x in model.parameters()),
        sources={key: digest(ROOT / key) for key in ("refocus.py", Path(__file__).name)},
    )
    with dst.open("xb") as f:
        torch.save(dict(model=model.state_dict(), actions=ACTIONS, meta=meta), f)
    path.write_text(json.dumps(dict(meta, sha256=digest(dst)), indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify", action="store_true")
    train(**vars(parser.parse_args()))

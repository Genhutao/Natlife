"""Learn selective review from simulated evidence-recovery trials, independent of spoken dialogue."""

import json
from pathlib import Path

import torch
from torch.nn import functional as F

from .attention_budget import INPUTS, AttentionBudget
from .concept_train import ROOT
from .continual import digest


def turns(gen, b, n):
    def u():
        return torch.rand((b, n), generator=gen)

    cue = u()
    importance = u()
    unresolved = (u() < 0.26).float()
    conflict = (u() < 0.12).float()
    fresh = u().pow(1.2)
    evidence = u()
    cost = u()
    strength = u()[:, :1].expand(-1, n)
    busy = (u()[:, :1] < 0.26).float().expand(-1, n)
    salience = u()
    related = (u() < 0.70).float()
    x = torch.stack(
        [
            cue,
            importance,
            unresolved,
            conflict,
            fresh,
            evidence,
            cost,
            strength,
            busy,
            salience,
            related,
        ],
        -1,
    )

    # A cheap near-term read can resolve a pending cue, prevent a conflict or
    # yield contextual evidence. Redundant or unrelated reads incur time only.
    reachable = (0.12 + 0.88 * cue) * (0.12 + 0.88 * evidence) * (0.09 + 0.91 * related)
    useful = (0.12 + 0.88 * fresh) * (0.35 + 0.38 * importance + 0.27 * salience)
    benefit = reachable * useful * (0.9 + 0.82 * unresolved + 0.7 * conflict)
    burden = (0.07 + 0.13 * cost) * (1.7 - 1.27 * strength) * (1 + 0.35 * busy)
    gain = benefit - burden
    join = (
        ((conflict + unresolved) > 0)
        & (evidence > 0.5)
        & (cue > 0.6)
        & (related > 0)
        & (fresh > 0.40)
        & (cost < 0.77)
    )
    return x, gain, join


def validate(m, gen, n):
    x, ideal, sync = turns(gen, 2048, n)
    out = {}
    for arm in ("full", "no_goal", "no_grounding", "no_novelty", "no_effort"):
        a = x.clone()
        if arm == "no_goal":
            a[:, :, [1, 2, 3, 9]] = 0
        if arm == "no_grounding":
            a[:, :, [0, 5, 10]] = 0.5
        if arm == "no_novelty":
            a[:, :, 4] = 1
        if arm == "no_effort":
            a[:, :, 7] = 0.5
        guess, joint, mix = m(a)
        choices = F.pad(guess, (1, 0)).argmax(1)
        truth = F.pad(ideal, (1, 0))
        reward = truth.gather(1, choices[:, None]).squeeze(1)
        optimum, goal = truth.max(1)
        out[arm] = dict(
            chosen=int((goal == choices).sum()),
            quiet=int((choices == 0).sum()),
            reward=round(float(reward.mean()), 6),
            opportunity_cost=round(float((optimum - reward).mean()), 6),
            join_f1=round(
                float((2 * ((joint > 0) & sync).sum()) / ((joint > 0).sum() + sync.sum()).clamp_min(1)),
                5,
            ),
            usage=[round(float(p), 3) for p in mix.mean((0, 1))],
        )
    return out


def train():
    path = ROOT / "adapters/n1_attention_budget.pt"
    if path.exists():
        raise FileExistsError(path)
    torch.set_num_threads(1)
    torch.manual_seed(8318)
    g = torch.Generator().manual_seed(187423)
    m = AttentionBudget()
    opt = torch.optim.AdamW(m.parameters(), lr=0.005)
    steps = 3500
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=0.0002)
    for i in range(steps):
        x, y, t = turns(g, 96, 7)
        v, j, mix = m(x)
        rank = F.cross_entropy(F.pad(v, (1, 0)) * 18, F.pad(y, (1, 0)).argmax(1))
        loss = (
            F.smooth_l1_loss(v, y, beta=0.04)
            + 0.08 * rank
            + 0.06 * F.binary_cross_entropy_with_logits(j, t.float(), pos_weight=j.new_tensor(3))
        )
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1, error_if_nonfinite=True)
        opt.step()
        sch.step()
        if i % 700 == 0:
            print(i, round(float(loss.detach()), 6), flush=True)
    m.eval()
    with torch.inference_mode():
        tests = {str(k): validate(m, torch.Generator().manual_seed(533 + 17 * k), k) for k in [1, 4, 12]}
    torch.save(dict(inputs=INPUTS, model=m.state_dict()), path)
    info = dict(
        seed=187423,
        steps=steps,
        choices=steps * 96 * 7,
        validation_groups=2048,
        eval=tests,
        sha256=digest(path),
        sources=[digest(Path(__file__)), digest(ROOT / "attention_budget.py")],
        params=sum(t.numel() for t in m.parameters()),
        scope="Simulated costs and retrieval utility, independent seeds. Tests effort allocation only. No chat text.",
    )
    (ROOT / "results/train_n1_attention_budget.json").write_text(
        json.dumps(info, indent=2) + "\n", encoding="utf8"
    )
    print(tests["4"], flush=True)


if __name__ == "__main__":
    train()

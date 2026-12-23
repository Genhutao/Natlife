"""Simulated attention opportunities, including no-address and saturation controls."""

import json

import torch
from torch.nn import functional as F

from .concept_train import ROOT
from .continual import digest
from .resonance import ACTIONS, INPUTS, NAME, Resonance


def sample(n):
    def flag(p):
        return (torch.rand(n) < p).float()

    live = flag(0.81)
    memory = flag(0.45) * live
    adjacent = flag(0.48) * memory
    affect = flag(0.69) * live * (1 - memory)
    spoke = flag(0.52)
    silence = torch.rand(n)
    strength = torch.rand(n)
    urge = torch.rand(n)
    voice = flag(0.91) * live
    x = torch.stack((live, memory, adjacent, affect, spoke, silence, strength, urge, voice), 1)
    used = (torch.rand(n, len(ACTIONS)) < torch.rand(n, 1) * 0.91).float()
    used[:, 0] = 0
    # Prefer strong live evidence, counterfactual comparisons and new acts
    # before unguided imagery. Repetition and weak signals favour wandering.
    scores = torch.stack(
        (
            0.47 + 0.27 * silence - 0.14 * strength,
            live * adjacent * (0.99 + 0.16 * strength),
            live * memory * (0.85 + 0.1 * strength),
            live * (0.54 + 0.28 * strength + 0.16 * affect),
            live * voice * (0.49 + 0.22 * urge + 0.21 * spoke + 0.12 * strength),
            live * (0.21 + 0.34 * silence + 0.17 * strength + 0.28 * urge),
            live * spoke * (0.69 + 0.12 * strength + 0.06 * silence),
        ),
        1,
    )
    scores = scores - used * 1.2
    return x, used, scores


def run(steps=2600, seed=875133):
    path = ROOT / "adapters" / (NAME + ".pt")
    report = ROOT / "results" / ("train_" + NAME + ".json")
    if path.exists() or report.exists():
        raise FileExistsError(path)
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    m = Resonance()
    opt = torch.optim.AdamW(m.parameters(), lr=0.005)
    for _ in range(steps):
        x, seen, y = sample(192)
        pred = m(x, seen)
        loss = F.cross_entropy(pred, y.argmax(1)) + 0.25 * F.mse_loss(pred / 22, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    with torch.no_grad():
        x, seen, y = sample(24576)
        pred = m.eval()(x, seen).argmax(1)
        gold = y.argmax(1)
        scores = {
            key: dict(same=int(((gold == i) & (pred == i)).sum()), total=int((gold == i).sum()))
            for i, key in enumerate(ACTIONS)
        }
        print(scores, flush=True)
        accuracy = float((pred == gold).float().mean())
        print(accuracy, flush=True)
    with path.open("xb") as f:
        torch.save(dict(model=m.state_dict(), schema=(INPUTS, ACTIONS)), f)
    report.write_text(
        json.dumps(
            dict(
                seed=seed,
                steps=steps,
                scores=scores,
                accuracy=accuracy,
                parameters=sum(p.numel() for p in m.parameters()),
                source={p: digest(ROOT / p) for p in ("resonance.py", "resonance_fit.py")},
                sha256=digest(path),
            ),
            indent=2,
        )
        + "\n",
        encoding="utf8",
    )


if __name__ == "__main__":
    run()

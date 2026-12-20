"""Paired interventions, unseen phrasings and actors, no textual query."""

import json
import random
from dataclasses import asdict

import torch

from .concept_eval import load
from .concept_session import Session
from .concept_train import ROOT, batch, tokens
from .continual import digest
from .idle_train import episode

PAIRS = {
    "emotion": ("紧张", "开心", "难过"),
    "request": ("难过", "安静", "倾听"),
    "feedback": ("继续", "完成", "失败"),
    "resume": ("失败", "继续", "完成"),
}


def scenarios(n=64):
    for kind, (old, left, right) in PAIRS.items():
        for i in range(n):
            size = [8, 12, 16, 28][i // 16 % 4]

            def case(current):
                return episode(random.Random(38565 + i), size, test=True, change=(old, current))

            a, b = case(left), case(right)
            assert a.target != b.target and a.second == b.second
            assert [j for j, (x, y) in enumerate(zip(a.turns, b.turns)) if x != y] == [a.second]
            yield kind, a, b


@torch.inference_mode()
def score(model, samples):
    values = {}
    for start in range(0, len(samples), 32):
        part = samples[start : start + 32]
        x, l, q, ql = batch(part)
        mem = model.remember(x, l)
        for ablation in ("", "focus", "concept", "hop", "decay", "affect") + (
            ("conflict",) if model.conflict else ()
        ):
            result = model(q, ql, memory=mem, ablate=ablation)
            correct = result["logits"].argmax(-1) == torch.tensor([tokens(s.target)[0] for s in part])
            values[ablation or "full"] = values.get(ablation or "full", 0) + int(correct.sum())
            if not ablation:
                values["both"] = values.get("both", 0) + int(correct.view(-1, 2).all(1).sum())
                for field in ("focus", "first", "second"):
                    labels = torch.tensor([getattr(s, field) for s in part])
                    correct &= (labels < 0) | (result[field].argmax(-1) == labels)
                values["sourced"] = values.get("sourced", 0) + int(correct.sum())
    return dict(n=len(samples), **values)


def run(name):
    path = ROOT / "adapters" / (name + ".pt")
    m = load(path)
    results = dict(sha256=digest(path), seed=38565, pairs={}, examples=[])
    cases = list(scenarios())
    for k in PAIRS:
        data = [s for kind, a, b in cases if k == kind for s in (a, b)]
        results["pairs"][k] = score(m, data)
        for s in data[:2]:
            live = Session(m)
            for line in s.turns:
                live.record(line)
            results["examples"].append(dict(kind=k, case=asdict(s), output=live.predict(None)))
    stale = [episode(random.Random(i + 50392), 16, test=True, stale=True) for i in range(128)]
    results["stale"] = score(m, stale)
    print(name, results["pairs"], results["stale"])
    (ROOT / "results" / f"idle_{name}.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2), encoding="utf8"
    )


if __name__ == "__main__":
    torch.set_num_threads(3)
    import sys

    for name in sys.argv[1:] or ["n1_depth", "n1_idle", "n1_signals", "n1_bind", "n1_mixture"]:
        run(name)

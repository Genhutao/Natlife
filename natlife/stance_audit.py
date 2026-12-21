"""Evaluate independently written probes, then repeat the same neural reads on DirectML."""

import argparse
import json
import warnings
from collections import Counter, defaultdict
from unittest.mock import patch

import torch

from .concept_train import ROOT
from .continual import digest
from .gpu_check import rotation
from .stance import LABELS, Empathy
from .stance_probes import PROBES
from .timeline import batch_text


def scores(values, gold):
    correct = torch.stack([x.argmax(dim=-1) == y for x, y in zip(values[:3], gold, strict=True)], dim=1)
    output = dict(
        total=len(correct),
        mood=int(correct[:, 0].sum()),
        intent=int(correct[:, 1].sum()),
        owner=int(correct[:, 2].sum()),
        joint=int(correct.all(1).sum()),
    )
    return output


@torch.inference_mode()
def evaluate(name, gpu=False):
    torch.set_num_threads(2)
    model = Empathy.load(name)
    tag = "gpu_" if gpu else "eval_"
    report = dict(
        name=name,
        weights=digest(ROOT / "adapters" / (name + ".pt")),
        probes=digest(ROOT / "stance_probes.py"),
        torch=str(torch.__version__),
    )
    ids, lengths = batch_text([x.text for x in PROBES])
    fields = ("mood", "intent", "owner")
    gold = [
        torch.tensor([v.index(getattr(x, field)) for x in PROBES])
        for field, v in zip(fields, LABELS, strict=True)
    ]
    raw = model(ids, lengths)[:-1]
    report["full"] = scores(raw, gold)
    if gpu:
        import neural.model as neural
        import torch_directml as dml

        device = dml.device()
        report["device"] = dml.device_name(0).strip("\0")
        with warnings.catch_warnings():
            warnings.filterwarnings("error", message=".*will fall back to run on the CPU.*")
            with patch.object(neural, "_apply_rope", rotation(model.attn_config.head_dim, device)):
                model.to(device)
                assert all(p.device == device for p in model.parameters())
                hardware = model(ids.to(device), lengths.to(device))[:-1]
                assert all(t.device == device for t in hardware)
                hw = [t.cpu() for t in hardware]
        report.update(
            hardware=scores(hw, gold),
            errors=[float((x - y).abs().max()) for x, y in zip(raw, hw, strict=True)],
            agreement=[
                int((x.argmax(-1) == y.argmax(-1)).reshape(len(PROBES), -1).all(1).sum())
                for x, y in zip(raw, hw, strict=True)
            ],
        )
        report["passed"] = min(report["agreement"]) == len(PROBES) and max(report["errors"]) < 0.001
    else:
        for ablation in ("future", "focus", "mix"):
            report[ablation] = scores(model(ids, lengths, ablation), gold)
        by_category = defaultdict(Counter)
        examples = []
        for j, row in enumerate(PROBES):
            acc = by_category[row.category]
            acc["total"] += 1
            prediction = tuple(v[int(p[j].argmax())] for v, p in zip(LABELS, raw[:3], strict=True))
            truth = tuple(getattr(row, k) for k in fields)
            for k, x, y in zip(fields, prediction, truth, strict=True):
                acc[k] += int(x == y)
            acc["joint"] += int(prediction == truth)
            if prediction != truth:
                examples.append(
                    dict(
                        key=row.key,
                        expected=truth,
                        prediction=prediction,
                        confidence=[round(float(p[j].softmax(-1).max()), 4) for p in raw[:3]],
                    )
                )
        report.update(categories=by_category, mistakes=examples)
    (ROOT / "results" / (tag + name + ".json")).write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf8"
    )
    print({k: v for k, v in report.items() if k not in ("mistakes", "categories", "probes", "weights")})
    if gpu and not report["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", choices=("n1_stance", "n1_tone", "n1_felt"), default="n1_stance")
    ap.add_argument("--gpu", action="store_true")
    evaluate(**vars(ap.parse_args()))

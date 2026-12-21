"""Span, source, ablation and interference checks. Never use expected strings in the reader."""

import argparse
import json
import warnings
from collections import Counter, defaultdict
from datetime import date, timedelta
from random import Random

import torch

from .concept_train import ROOT
from .continual import digest
from .fact_exercises import sample
from .fact_session import Book
from .fact_train import batch, draw, metrics
from .reader import load_reader


def stress(model, rows, seed):
    rng = Random(seed)
    day = date(2026, 2, 1)
    results = defaultdict(Counter)
    examples = []
    for i, x in enumerate(rows):
        words = tuple(x.turns[k][l:r] for k, l, r in x.answers)
        sources = tuple(k + 1 for k, l, r in x.answers)
        book = Book()
        for turn, text in enumerate(x.turns, 1):
            book = book.add(model, text, day, turn)
        for noise in (0, 8, 32, 96):
            while len(book.notes) < len(x.turns) + noise:
                extra = sample(rng, False)
                if extra.family != x.family:
                    book = book.add(model, rng.choice(extra.turns), day, len(book.notes) + 1)
            item = book.recall(model, x.question, day)
            full = (
                item.words == words
                and item.sources == sources
                and (bool(words) or item.kind == "missing")
            )
            group = results[noise]
            group["questions"] += 1
            group["all_correct"] += int(full)
            group["bytes"] += sum(n.size for n in book.notes)
            if words:
                group["answerable"] += 1
                group["exact_with_source"] += int(full)
                group["wrong_source"] += int(bool(item.sources) and item.sources != sources)
            else:
                group["lacking"] += 1
                group["abstained"] += int(not item.words)
            if i < 5:
                examples.append(
                    dict(family=x.family, noise=noise, recall=vars(item), words=words, sources=sources)
                )
        if book.recall(model, x.question, day + timedelta(days=32)).words:
            raise AssertionError("expired recall")
    return dict(counts=dict(results), examples=examples)


@torch.inference_mode()
def audit(name, seed=2651):
    torch.set_num_threads(2)
    rng = Random(seed)
    model = load_reader(name)
    report = dict(seed=seed, sha256=digest(ROOT / "adapters" / (name + ".pt")), results={})
    for heldout in (False, True):
        rows = [sample(rng, heldout) for _ in range(2350)]
        for ablation in ["", "concept", "link", "association", "focus", "mix"] if heldout else [""]:
            count = Counter()
            for i in range(0, len(rows), 32):
                count.update(metrics(model, rows[i : i + 32], ablate=ablation))
            label = ("heldout" if heldout else "in_domain") + ("_" + ablation if ablation else "")
            report["results"][label] = count
            print(label, count, flush=True)
    if name in ("n1_cues", "n1_reading", "n1_paths", "n1_trails","n1_anchor","n1_participant","n1_relay","n1_everyday","n1_committee"):
        from . import social_exercises

        social_rng = Random()
        social_rng.setstate(rng.getstate())

        for held in (False, True):
            count = Counter()
            for _ in range(64):
                rows = [social_exercises.sample(social_rng, held) for _ in range(32)]
                count.update(metrics(model, rows))
            label = "social_heldout" if held else "social_in_domain"
            report["results"][label] = count
            print(label, count, flush=True)
    other = []
    while len(other) < 512:
        r = draw(rng, heldout=True)
        if r.family == "ordinary":
            other.append(r)
    count = Counter()
    for i in range(0, len(other), 32):
        count.update(metrics(model, other[i : i + 32]))
    report["results"]["ordinary"] = count
    print("ordinary", count, flush=True)
    report["stress"] = stress(model, [sample(rng, True) for _ in range(96)], seed + 3)
    print(report["stress"]["counts"], flush=True)
    return report


@torch.inference_mode()
def gpu(name, seed=71315):
    import torch_directml as dml

    torch.set_num_threads(1)
    rng = Random(seed)
    cpu = load_reader(name)
    device = dml.device()
    results = []
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message=".*will fall back to run on the CPU.*")
        accelerator = load_reader(name).to(device)
        if any(p.device != device for p in accelerator.parameters()):
            raise RuntimeError("parameter not on DirectML")
        for n in (1, 4, 8, 16, 32):
            x = batch([sample(rng, True) for _ in range(n)])[:3]
            a = cpu(*x)
            b = accelerator(*(tensor.to(device) for tensor in x))
            if any(v.device != device for v in vars(b).values()):
                raise RuntimeError("unexpected CPU tensor")
            errors = {k: float((v - getattr(b, k).cpu()).abs().max()) for k, v in vars(a).items()}

            def choices(out):
                p = out.start.cpu().argmax(-1)
                widths = out.length.cpu().argmax(-1).gather(2, p[:, :, None]).squeeze(2)
                return torch.cat([out.kind.cpu().argmax(-1)[:, None], p, widths], dim=-1)

            same = (choices(a) == choices(b)).all(1)
            results.append(dict(n=n, identical=int(same.sum()), errors=errors))
            print(results[-1], flush=True)
    return dict(
        seed=seed,
        device=dml.device_name(0).strip("\0"),
        torch=str(torch.__version__),
        sha256=digest(ROOT / "adapters" / (name + ".pt")),
        results=results,
        passed=all(r["n"] == r["identical"] and max(r["errors"].values()) < 0.01 for r in results),
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--name",
        choices=("n1_facts", "n1_facts_pilot", "n1_cues", "n1_reading", "n1_paths", "n1_trails","n1_anchor","n1_participant","n1_relay","n1_everyday","n1_committee"),
        default="n1_facts",
    )
    ap.add_argument("--gpu", action="store_true")
    args = ap.parse_args()
    if not args.name.endswith("pilot"):
        meta = json.loads((ROOT / "results" / f"train_{args.name}.json").read_text(encoding="utf8"))
        if digest(ROOT / "adapters" / f"{args.name}.pt") != meta["sha256"]:
            raise ValueError("incomplete training")
    data = gpu(args.name) if args.gpu else audit(args.name)
    path = (
        ROOT
        / ("adapters" if args.name.endswith("pilot") else "results")
        / (("gpu_" if args.gpu else "eval_") + args.name + ".json")
    )
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf8")
    raise SystemExit(int(not data.get("passed", True)))

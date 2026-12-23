"""Factor-conditioned AST model.

A frozen reader supplies per-factor distributions. The predictive probabilities
are continuous inputs, not an index into a list of plans. A single grammar
decoder handles every question and does not call a compiler or recover a source.
"""

from __future__ import annotations

import argparse
import json
from random import Random
from time import monotonic

import torch
from torch import nn

from .continual import digest
from .induction_eval import commit
from .order_concepts import ConceptReader
from .program_binder import DIM, SUMMARY, Binder, Writer
from .program_binder_fit import (
    RESULTS, ROOT, SEED, get_data, metadata, path, peak_mb, save_new, stream,
)


class FactoredBinder(Binder):
    def __init__(self, words, fields, symbols, edges, widths):
        super().__init__(words, fields, symbols, edges)
        self.reader = ConceptReader(words, [range(n) for n in widths])
        self.reader.requires_grad_(False)
        self.factor_summary = nn.Sequential(
            nn.Linear(sum(widths), SUMMARY, bias=False), nn.LayerNorm(SUMMARY),
        )
        self.projections = nn.ModuleList(nn.Linear(n, 2 * DIM) for n in widths)
        self.use_factors = True

    def train(self, mode=True):
        super().train(mode)
        self.reader.eval()
        return self

    def encode(self, inputs):
        summary, keys, values, padding = super().encode(inputs)
        if not self.use_factors:
            return summary, keys, values, padding
        with torch.no_grad():
            distributions = [z.softmax(-1) for z in self.reader(inputs[:, :, 0])]
        confidence = distributions[0][:, 1:]
        latent = self.factor_summary(torch.cat(distributions, 1))
        memory = torch.stack([
            layer(probs) for layer, probs in zip(self.projections, distributions, strict=True)
        ], dim=1)
        question = summary * (1 - 0.96 * confidence) + latent * confidence
        key, value = memory.chunk(2, dim=-1)
        gain = confidence[:, :, None]
        text = values * (1 - 0.90 * gain)
        keys = torch.cat((keys * (1 - gain), key.transpose(1, 2) * gain), 2)
        values = torch.cat((text, value * gain), 1)
        padding = torch.cat((padding, padding.new_zeros(len(padding), len(distributions))), 1)
        return question, keys, values, padding


class FactoredWriter(Writer):
    def __init__(self, package, widths):
        self.vocab = package["vocab"]
        self.tags = package["tags"]
        self.symbols = package["symbols"]
        self.actions = {a: i for i, a in enumerate(self.symbols) if i >= 2}
        self.net = FactoredBinder(
            len(self.vocab) + 2, len(self.tags) + 1, self.symbols, package["edges"], widths
        )
        self.net.load_state_dict(package["weights"])
        self.net.eval()
        self.slots = {slot: frozenset(options) for slot, options in package["options"].items()}


def fit(tag, threads, seed, epochs, batch):
    model_file = path(tag, ".pt")
    log_file = path(tag + "_epochs", ".json")
    report_file = path(tag + "_training", ".json", RESULTS)
    if any(p.exists() for p in (model_file, log_file, report_file)):
        raise FileExistsError("run label already started")
    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)
    torch.manual_seed(seed)
    rng = Random(seed)
    start = monotonic()
    data, stamp = get_data()
    spec = data["spec"]
    reader_file = path("reader", ".pt")
    reader = torch.load(reader_file, weights_only=True, map_location="cpu")
    view = reader["report"]
    saved = json.loads(path("reader_training", ".json", RESULTS).read_text(encoding="utf8"))
    if (view["manifest"] != data["manifest"] or stamp != view["data_digest"]
            or dict(**view, sha256=digest(reader_file)) != saved
            or digest(ROOT / "program_binder_reader.py") != view["source"]):
        raise ValueError("reader provenance mismatch")
    extra = {name: digest(ROOT / name) for name in ("program_binder_reader.py", "program_binder_factors.py")}
    model = FactoredBinder(
        len(spec["vocab"]) + 2, len(spec["tags"]) + 1, spec["symbols"], spec["edges"], reader["widths"]
    )
    model.reader.load_state_dict(reader["reader"])
    model.train()
    trainable = [p for p in model.parameters() if p.requires_grad]
    count = sum(p.numel() for p in model.parameters())
    updated = sum(p.numel() for p in trainable)
    print("factor-conditioned policy", count, updated, flush=True)
    opt = torch.optim.AdamW(trainable, lr=0.004, weight_decay=0.005, foreach=False)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs, eta_min=0.00024)
    history = []
    for epoch in range(1, epochs + 1):
        scores = torch.zeros(4, dtype=torch.long)
        t0 = monotonic()
        steps = 0
        average = 0
        for args in stream(data, rng, batch, epoch, epochs):
            opt.zero_grad(set_to_none=True)
            loss, hits = model.loss(*args)
            loss.backward()
            if not history and not steps:
                missing = [name for name, p in model.named_parameters() if p.requires_grad and p.grad is None]
                if missing:
                    raise ValueError(f"unconnected parameters: {missing}")
                if any(p.grad is not None for p in model.reader.parameters()):
                    raise ValueError("reader is not frozen")
            torch.nn.utils.clip_grad_norm_(trainable, 1.0, error_if_nonfinite=True)
            opt.step()
            scores += hits
            steps += 1
            average += float(loss.detach())
        schedule.step()
        hit, total, d_hit, d_total = scores.tolist()
        history.append(dict(
            epoch=epoch, correct=hit, positions=total, divergence_correct=d_hit, divergences=d_total,
            accuracy=round(hit / total, 6), branch_accuracy=round(d_hit / d_total, 6),
            loss=round(average / steps, 6), seconds=round(monotonic() - t0, 2),
            elapsed=round(monotonic() - start, 2), peak_mb=peak_mb(),
        ))
        commit(log_file, history)
        print(history[-1], flush=True)
    if metadata() != data["manifest"]["sources"] or any(digest(ROOT / p) != h for p, h in extra.items()):
        raise ValueError("training sources changed")
    report = dict(
        architecture="factored", tag=tag, seed=seed, epochs=epochs, batch=batch, cpu_threads=threads,
        torch=str(torch.__version__), data_digest=stamp, manifest=data["manifest"], training=data["stats"],
        parameters=count, gradient_connected=updated, fixed_parameters=count - updated,
        steps=history, peak_mb=peak_mb(), extra_sources=extra,
        reader=digest(reader_file), factor_widths=reader["widths"],
        scope="Independent per-factor probabilities from the fit partition. Same AST decoder and teaching split.",
    )
    save_new(dict(**spec, weights=model.state_dict(), report=report), model_file)
    commit(report_file, dict(**report, sha256=digest(model_file)))
    print("trained", report_file.name, digest(model_file), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("tag")
    parser.add_argument("--epochs", type=int, default=52)
    parser.add_argument("--batch", type=int, default=40)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--threads", type=int, default=2, choices=(1, 2, 3))
    fit(**vars(parser.parse_args()))


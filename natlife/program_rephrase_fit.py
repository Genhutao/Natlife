"""Continue the causal program writer on diverse prompts, retaining its canonical action labels."""

from __future__ import annotations

import argparse
from random import Random
from time import monotonic

import torch
from torch.nn import functional as F

from .continual import digest
from .induction_eval import commit
from .program_binder import pad
from .program_binder_fit import RESULTS, ROOT, peak_mb, save_new
from .program_reason import Reasoner
from .program_reason_data import compile_course
from .program_reason_fit import memory, optimize, path
from .program_reason_fit import sources as inherited
from .program_rephrase_course import training

FILES = ("program_reason_run.py", "program_rephrase_course.py", "program_rephrase_fit.py")
LEXICAL = {"engine.words.weight", "engine.reader.letters.weight", "engine.shape.reader.letters.weight"}


def sources():
    return {**inherited(), **{k: digest(ROOT / k) for k in FILES}}


def transplant(net, spec, package):
    for key in ("tags", "symbols", "options", "edges"):
        if package[key] != spec[key]:
            raise ValueError("program grammar changed")
    old, new = package["vocab"], spec["vocab"]
    states = net.state_dict()
    if states.keys() != package["weights"].keys():
        raise ValueError("unexpected layer names")
    with torch.no_grad():
        ids = torch.tensor([i for w, i in new.items() if w in old], dtype=torch.long)
        refs = torch.tensor([old[w] for w in new if w in old], dtype=torch.long)
        missing = [(i, [old.get(c, 1) for c in w]) for w, i in new.items() if w not in old]
        for key, value in states.items():
            src = package["weights"][key]
            if key in LEXICAL:
                value[:2].copy_(src[:2])
                value[ids] = src[refs]
                for index, chars in missing:
                    value[index].copy_(src[chars].mean(0))
            else:
                if value.shape != src.shape:
                    raise ValueError("unexpected layer shape")
                value.copy_(src)
    net.load_state_dict(states)
    return len(ids)


class Aligned(Reasoner):
    """Match different formulations at the latent slots. No extra inference inputs."""

    def register_examples(self, data):
        self.forms = {tuple(y.tolist()): forms for forms, _, y, _, _ in data["rows"]}
        if len(self.forms) != len(data["rows"]):
            raise ValueError("duplicate action traces")

    def objective(self, questions, states, y, marks, concepts, positive, drafts, corrupt, errors):
        # Perturb only the lexical n-grams. Keep unigrams and padding intact.
        q = questions.clone()
        mask = torch.rand((*q.shape[:2], 1)) < 0.21
        q[:, :, 1:].masked_fill_(mask, 0)
        primary, stats = super().objective(
            q, states, y, marks, concepts, positive, drafts, corrupt, errors
        )
        # One reference per training label, even for uncommon programs. Its
        # representation is detached, not supplied as context to the writer.
        rows = [self.forms[tuple(t[t.ne(0)].tolist())] for t in y]
        stable = pad([row[0] for row in rows])
        with torch.no_grad():
            target = self.question(stable)
        learned = self.question(q)
        distance = (1 - F.cosine_similarity(learned, target, dim=-1)).mean()
        return primary + 0.22 * distance, stats


def fit(tag, epochs, batch, seed, copies):
    from .program_reason_run import provenance

    if min(epochs, batch, copies) < 1:
        raise ValueError("positive dimensions required")
    dest, log, report = path(tag, ".pt"), path(tag, "_epochs.json"), path(tag, "_training.json", RESULTS)
    if any(f.exists() for f in (dest, log, report)):
        raise FileExistsError(tag)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.manual_seed(seed)
    start = monotonic()
    source = sources()
    model, record, saved = provenance("a")
    package = torch.load(model, map_location="cpu", weights_only=True)
    if dict(**package.pop("report"), sha256=digest(model)) != saved:
        raise ValueError("stale parent")
    train, info = training(seed, copies)
    if saved["manifest"] != info["parent"]:
        raise ValueError("split changed")
    data = compile_course(train, info)
    del train
    for key in ("programs", "positions", "semantic_digest", "positives"):
        if data["stats"][key] != saved["training"][key]:
            raise ValueError("labels changed")
    widths = saved["factor_widths"]
    net = Aligned(data["spec"], widths, data["stats"]["semantic_count"])
    shared = transplant(net, data["spec"], package)
    net.register_examples(data)
    del package
    params = sum(p.numel() for p in net.parameters())
    active = sum(p.numel() for p in net.parameters() if p.requires_grad)
    print("prepared", data["stats"], "shared", shared, "commit", memory(), flush=True)
    history = []
    for row in optimize(net, data, Random(seed), epochs, batch, False):
        history.append(dict(**row, elapsed=round(monotonic() - start, 2)))
        commit(log, history)
        print(history[-1], flush=True)
    if source != sources() or not all(p.isfinite().all() for p in net.parameters()):
        raise ValueError("nonfinite or source drift")
    if provenance("a")[2] != saved:
        raise ValueError("parent drift")
    description = dict(
        architecture="rephrase",
        tag=tag,
        seed=seed,
        epochs=epochs,
        batch=batch,
        cpu_threads=1,
        torch=str(torch.__version__),
        parent={"model": saved["sha256"], "report": digest(record), "shared_terms": shared},
        manifest=info,
        training=data["stats"],
        parameters=params,
        gradient_connected=active,
        fixed_parameters=params - active,
        steps=history,
        factor_widths=widths,
        sources=source,
        peak_mb=peak_mb(),
        peak_commit_mb=memory(),
    )
    save_new(dict(**data["spec"], weights=net.state_dict(), report=description), dest)
    commit(report, dict(**description, sha256=digest(dest)))
    print("trained", report.name, digest(dest), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("tag")
    cli.add_argument("--epochs", type=int, default=20)
    cli.add_argument("--batch", type=int, default=12)
    cli.add_argument("--seed", type=int, default=251309)
    cli.add_argument("--copies", type=int, default=14)
    fit(**vars(cli.parse_args()))

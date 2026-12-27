"""Package two independently trained readers and verify the resulting checkpoint."""

import json

import torch

from .affect_follow import FORMAT, NAME, Reader
from .affect_follow_eval import evaluate
from .concept_train import ROOT
from .continual import digest
from .neural_dialogue import restore

PARENTS = ("n1_affect_follow_b", "n1_affect_follow_a")


def build():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    target = ROOT / "adapters" / (NAME + ".pt")
    report = ROOT / "results" / ("train_" + NAME + ".json")
    if target.exists() or report.exists():
        raise FileExistsError(NAME)
    base, second = (restore(n) for n in PARENTS)
    if base["format"] != FORMAT or second["format"] != FORMAT:
        raise ValueError("reader and verifier have different labels")
    parents = {}
    for name in PARENTS:
        meta = json.loads((ROOT / "results" / ("train_" + name + ".json")).read_text("utf8"))
        if digest(ROOT / "adapters" / (name + ".pt")) != meta["sha256"]:
            raise RuntimeError("training artifact mismatch")
        parents[name] = meta["sha256"]
    with target.open("xb") as f:
        torch.save(dict(format=FORMAT, model=base["model"], verification=second["model"]), f)
    loaded = Reader.load(NAME)
    results = evaluate(loaded)
    print(results["ok"], results["total"])
    for row in results["rows"]:
        if not row["ok"]:
            print(row)
    with report.open("x", encoding="utf8") as f:
        json.dump(
            dict(
                parents=parents,
                sha256=digest(target),
                results=results,
                params=sum(p.numel() for p in loaded.parameters()),
                code={p.name: digest(p) for p in sorted(ROOT.glob("affect_follow*.py"))},
            ),
            f,
            indent=2,
            ensure_ascii=False,
        )
        f.write("\n")


if __name__ == "__main__":
    build()

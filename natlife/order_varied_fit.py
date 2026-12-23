"""Train and test the robust reading intervention without the independent suite."""

import json

import torch

from .continual import digest
from .order_course import negatives
from .order_fit import MODEL, ROOT, STORE, info, measure
from .order_fragments import fragments
from .order_reader import Decoder, learn
from .order_variety import expand
from .program_actions_run import snapshot

CHECKPOINT = STORE / "order_varied.pt"
REPORT = ROOT / "results" / "order_varied.json"


def fit():
    if CHECKPOINT.exists() or REPORT.exists():
        raise FileExistsError(CHECKPOINT)
    _, course, src = snapshot()
    rows, noise, dev = expand(negatives(course))
    meta = info(src, rows, noise)
    for f in ("order_variety.py", "order_varied_fit.py"):
        meta["files"][f] = digest(ROOT / f)
    print("train", len(rows), len(noise), flush=True)
    model, log = learn(rows, noise, snippets=fragments())
    report = dict(meta=meta, fit=log, baseline=digest(MODEL), evaluation={})
    for key, m in (
        ("prior", torch.load(MODEL, map_location="cpu", weights_only=True)["model"]),
        ("expanded", model),
    ):
        reader = Decoder(m)
        score = {k: measure(reader, v) for k, v in dev.items()}
        print(key, [v["scores"] for v in score.values()], flush=True)
        report["evaluation"][key] = score
    with CHECKPOINT.open("xb") as f:
        torch.save(dict(model=model, report=report), f)
    REPORT.write_text(
        json.dumps(dict(report, sha256=digest(CHECKPOINT)), indent=2, ensure_ascii=False) + "\n",
        encoding="utf8",
    )


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    fit()

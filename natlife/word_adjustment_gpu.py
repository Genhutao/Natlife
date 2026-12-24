"""Verify scalar roles, direction, use of prior feedback and both expression heads."""

import argparse
from importlib.metadata import version
from itertools import product
from pathlib import Path

import torch

from .concept_train import ROOT
from .continual import digest
from .native_trace_fit import write_report
from .path_gpu import compare
from .role_goal_plan import vector
from .word_adjustment import FORMS, NAME, STYLES, VARIANTS, VOICE, inputs, stimulus
from .word_adjustment_cases import cases
from .word_adjustment_session import load


@torch.inference_mode()
def run(tag, name=NAME):
    import torch_directml as dml

    if not tag.isalnum() or not name.isidentifier():
        raise ValueError(tag)
    dst = ROOT / "results" / ("gpu_word_adjustment_" + tag + ".json")
    if dst.exists():
        raise FileExistsError(dst)
    torch.set_num_threads(1)
    device = dml.device()
    if device.type != "privateuseone":
        raise RuntimeError("no DirectML")
    path = ROOT / "adapters" / (name + ".pt")
    start = digest(path)
    system = load(name)
    rows = [(t, p) for t, p, *_ in cases()]
    rows.extend((t, prev) for prev in ["lag", "rush", "faster", "long", "own_slow"] for t, *_ in cases())
    words = [(*s, r, v) for s, r, v in product(FORMS.values(), STYLES, VARIANTS)]
    args = (*inputs([s for s, _ in rows]), stimulus([k for _, k in rows]))
    report = {}
    for k, net, features in (
        ("read", system.reader, args),
        ("say", system.voice, (vector(words, VOICE),)),
        ("recall", system.recall, (vector(words, VOICE),)),
    ):
        stats = compare(net, features, device)
        report[k] = dict(parameters=sum(p.numel() for p in net.parameters()), **stats)
        print(k, stats, flush=True)
    if start != digest(path):
        raise ValueError("model changed")
    names = [
        Path(__file__).name,
        "word_adjustment.py",
        "word_adjustment_session.py",
        "word_adjustment_cases.py",
        "word_contrast.py",
        "path_gpu.py",
    ]
    data = dict(
        device=dml.device_name(0).strip(chr(0)),
        torch=str(torch.__version__),
        directml=version("torch-directml"),
        name=name,
        weights=start,
        sources={f: digest(ROOT / f) for f in names},
        inputs=len(rows),
        voice_inputs=len(words),
        results=report,
        passed=all(r["passed"] for r in report.values()),
        scope="Numerical and argmax parity on fitted networks. Includes untrained voice combinations and padding. No end-to-end GPU or semantic quality claim.",
    )
    write_report(dst, data)
    if not data["passed"]:
        raise RuntimeError("parity failed")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--tag", required=True)
    p.add_argument("--name", default=NAME)
    run(**vars(p.parse_args()))

"""Compare the two contextual question heads on CPU and DirectML."""

import argparse
from importlib.metadata import version
from pathlib import Path

import torch

from .concept_train import ROOT
from .continual import digest
from .moment import inputs
from .native_trace_fit import write_report
from .path_gpu import compare
from .word_axis import NAME
from .word_axis import Axis as Words
from .word_axis_cases import probes


def run(tag, name=NAME):
    import torch_directml as dml

    if not tag.isalnum() or not name.replace("_", "").isalnum():
        raise ValueError("bad option")
    path = ROOT / "results" / ("gpu_word_axis_" + tag + ".json")
    if path.exists():
        raise FileExistsError(path)
    torch.set_num_threads(1)
    device = dml.device()
    if device.type != "privateuseone":
        raise RuntimeError("no device")
    ck = ROOT / "adapters" / (name + ".pt")
    h = digest(ck)
    texts = [t for t, k in probes()]
    context = torch.eye(3).repeat_interleave(len(texts), 0)
    reader = Words.load(name)
    result = {}
    for k, m, args in (("reader", reader, (*inputs(texts * 3), context)),):
        row = compare(m, args, device)
        print(k, row, flush=True)
        result[k] = dict(parameters=sum(p.numel() for p in m.parameters()), **row)
    if digest(ck) != h:
        raise RuntimeError("weights changed")
    report = dict(
        device=dml.device_name(0).strip(chr(0)),
        torch=str(torch.__version__),
        directml=version("torch-directml"),
        inputs=len(texts) * 3,
        name=name,
        sha256=h,
        source=digest(Path(__file__)),
        compare=digest(ROOT / "path_gpu.py"),
        scope="Two heads of the contextual ellipsis model for three prior focus conditions. Memory binding and decoding stay on the host.",
        results=result,
        passed=all(row["passed"] for row in result.values()),
    )
    write_report(path, report)
    if not report["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--name", default=NAME)
    cli.add_argument("--tag", required=True)
    run(**vars(cli.parse_args()))

"""Compare CPU and hardware DirectML prediction heads on matched inputs."""

import argparse
import json
import warnings
from importlib.metadata import version
from pathlib import Path
from unittest.mock import patch

import torch
import torch.nn.functional as F

from .concept_train import ROOT
from .continual import digest
from .growth_gpu import LIMIT, equivalent
from .lexical_reader import ALIGNED, PERMUTED, LexicalReader, lookup
from .path_binder import PATH_NAME, PathBinder
from .practical_model import DOMAINS, LIMITS, WEIGHTS, Practical
from .reactivation_gpu import DeviceOps, all_classes
from .timeline import batch_text

EXAMPLES = (
    "橙色柜子的钥匙交给阿桐保管。",
    "阿桐那间办公室在哪层？",
    "昨天中午和我一起吃饭的人住哪里？",
    "我打算周末演出，找不到合适的排练场地，有什么办法？",
    "前面的安排先搁一下。",
    "能不能同时满足这两点？",
    "那句是我的假设，事情其实并没发生。",
    "我想自己做一份晚饭，只有十五分钟。",
)


def modules(names):
    ids = batch_text(EXAMPLES)[0]
    for name in names:
        path = ROOT / "adapters" / (name + ".pt")
        if name == PATH_NAME:
            yield path, name, PathBinder.load(), (ids,)
        else:
            model = LexicalReader.load(name)
            yield path, name, model, (ids, lookup(model.lexicon, ids))
    plan = Practical.load()
    yield WEIGHTS, "reader", plan.reader, (plan.reader.encode(EXAMPLES),)
    rows = torch.arange(len(DOMAINS) * len(LIMITS))
    domains = rows // len(LIMITS)
    limits = rows % len(LIMITS)
    yield WEIGHTS, "policy", plan.policy, (domains, limits, (limits + domains + 1) % len(LIMITS))
    yield WEIGHTS, "voice", plan.voice, (torch.arange(plan.voice.head[0].num_embeddings),)


def expand_classes(values, num_classes):
    # Explicit comparison avoids the backend's partial scatter.
    return (
        values[..., None] == torch.arange(num_classes, device=values.device, dtype=values.dtype)
    ).long()


def unpack_gru(cell, sample, state):
    # PyTorch's fused GRU operator dispatches a fallback on DirectML.
    ir, iz, candidate = F.linear(sample, cell.weight_ih, cell.bias_ih).chunk(3, -1)
    hr, hz, hidden = F.linear(state, cell.weight_hh, cell.bias_hh).chunk(3, -1)
    r = torch.sigmoid(ir + hr)
    z = torch.sigmoid(iz + hz)
    n = torch.tanh(candidate + r * hidden)
    return n + z * (state - n)


@torch.inference_mode()
def compare(net, args, device):
    def forward(dev):
        net.to(dev)
        inputs = tuple(x.to(dev) for x in args)
        result = net(*inputs)
        outputs = result if isinstance(result, tuple) else (result,)
        if not all(t.device == dev for t in (*net.parameters(), *net.buffers(), *inputs, *outputs)):
            raise RuntimeError("Unexpected host tensor")
        return {str(i): v.cpu() for i, v in enumerate(outputs)}

    ref = forward(torch.device("cpu"))
    with warnings.catch_warnings(), DeviceOps(device):
        warnings.filterwarnings("error", message=".*will fall back to run on the CPU.*")
        with (
            patch.object(torch.nn.GRUCell, "forward", unpack_gru),
            patch.object(F, "one_hot", expand_classes),
        ):
            actual = forward(device)
    return equivalent(ref, actual, all_classes)


def run(tag, names):
    import torch_directml as dml

    torch.set_num_threads(1)
    dev = dml.device()
    if dev.type != "privateuseone":
        raise RuntimeError("missing GPU")
    report = dict(
        source=digest(Path(__file__)),
        device=dml.device_name(0).strip(chr(0)),
        torch=str(torch.__version__),
        backend=str(dev),
        directml=version("torch-directml"),
        max_abs_limit=LIMIT,
        scope="Trained heads. GPU GRU uses explicit gate algebra and one-hot uses equality, CPU native. Text encoding, lexical indexing and result checks run on host.",
        models={},
    )
    for path, name, net, args in modules(names):
        print(name, flush=True)
        sha = digest(path)
        row = compare(net, args, dev)
        if sha != digest(path):
            raise RuntimeError("checkpoint changed during comparison")
        report["models"][name] = dict(
            sha256=sha, parameters=sum(p.numel() for p in net.parameters()), **row
        )
        print(row)
    passed = all(row["passed"] for row in report["models"].values())
    report["passed"] = passed
    (ROOT / "results" / f"gpu_{tag}.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf8"
    )
    return passed


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--base", action="store_true")
    args = cli.parse_args()
    if not run(
        "path_base" if args.base else "path_full",
        [PATH_NAME] if args.base else [PATH_NAME, ALIGNED, PERMUTED],
    ):
        raise SystemExit(1)

"""Per-head parity using a true DirectML forward and the trained checkpoints."""

import json
from importlib.metadata import version
from pathlib import Path

import torch

from .concept_train import ROOT
from .continual import digest
from .lexical_reader import lookup
from .occasion_aspect import ASPECT, AspectReader
from .occasion_model import NAME, OccasionReader
from .occasion_pivot import NAME as PIVOT
from .occasion_pivot import Pivot
from .path_gpu import compare
from .practical_model import WEIGHTS_V2, Practical
from .refocus import NAME as POLICY
from .refocus import Refocus
from .refocus_fit import samples
from .timeline import batch_text

TEXTS = (
    "前天下午，我跟小溪在东城看电影。",
    "是我记错了，其实去的是西园。",
    "还有个细节，碰巧下了雨。",
    "我昨天跟谁一起吃的晚饭？",
    "我问的是去逛市场的那次。",
    "上个月中旬吃了什么，我完全没有印象。",
    "周末想给盆栽补点水，又怕阳台积水。",
    "我没去看演出，留在公司加班了。",
    "她说她去了唱片店。",
    "十一天前在什么地方买了零食？",
)


def jobs():
    ids = batch_text(TEXTS)[0]
    for name, kind in ((NAME, OccasionReader), (ASPECT, AspectReader)):
        net = kind.load(name)
        yield name, ROOT / "adapters" / (name + ".pt"), net, (ids, lookup(net.lexicon, ids))
    change = Pivot.load()
    yield PIVOT, ROOT / "adapters" / (PIVOT + ".pt"), change, (ids, lookup(change.lexicon, ids))
    x, _ = samples(96, 17, 5)
    for name in (POLICY, POLICY + "_checked"):
        yield name, ROOT / "adapters" / (name + ".pt"), Refocus.load(name), x
    plan = Practical.load(WEIGHTS_V2)
    yield "practical_v2_reader", WEIGHTS_V2, plan.reader, (plan.reader.encode(TEXTS),)
    domains, limits = map(len, plan.reader.labels[1:3])
    z = torch.arange(domains * limits)
    yield "practical_v2_policy", WEIGHTS_V2, plan.policy, (z // limits, z % limits, (z + 5) % limits)
    yield (
        "practical_v2_voice",
        WEIGHTS_V2,
        plan.voice,
        (torch.arange(plan.voice.head[0].num_embeddings),),
    )


def run():
    import torch_directml as dml

    torch.manual_seed(28673)
    torch.set_num_threads(1)
    device = dml.device()
    if device.type != "privateuseone":
        raise RuntimeError("DirectML unavailable")
    results = {}
    for name, path, net, args in jobs():
        print(name, flush=True)
        h = digest(path)
        result = compare(net, args, device)
        if digest(path) != h:
            raise RuntimeError("weight changed")
        results[name] = dict(sha256=h, parameters=sum(p.numel() for p in net.parameters()), **result)
        print(result, flush=True)
    audit = dict(
        source=digest(Path(__file__)),
        compare=digest(ROOT / "path_gpu.py"),
        device=dml.device_name(0).strip(chr(0)),
        torch=str(torch.__version__),
        directml=version("torch-directml"),
        scope="Trained forwards only. Host encoding, lexical address lookup, evidence index and rendering. GPU uses equality for one-hot. Warnings of CPU fallback cause failure.",
        results=results,
        passed=all(row["passed"] for row in results.values()),
    )
    (ROOT / "results" / "gpu_occasion.json").write_text(
        json.dumps(audit, indent=2) + "\n", encoding="utf8"
    )
    if not audit["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    run()

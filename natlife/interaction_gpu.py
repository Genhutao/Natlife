"""Forward parity for reading, updating, aging, and expressing evaluations."""

import json
from importlib.metadata import version
from pathlib import Path

import torch
from torch.nn import functional as F

from .concept_train import ROOT
from .continual import digest
from .impulse_gpu import Decoder
from .interaction_influence import NAME as gate
from .interaction_influence_fit import sample
from .interaction_read import encode
from .interaction_session import READER, Feedback
from .interaction_synapses import NAME as syn
from .interaction_synapses import WIDTH
from .interaction_voice import ACTS, MAX_NAME, MOODS, ROLES, VARIANTS, Acknowledge
from .interaction_voice import NAME as voice
from .path_gpu import compare


class Consolidate(torch.nn.Module):
    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, state, deltas, votes, gap):
        for step in range(deltas.shape[1]):
            state = self.net.revise(state, deltas[:, step], votes[:, step])
        return self.net(state, gap), state


def jobs():
    f = Feedback.load()
    samples = [
        "我喜欢你逗我",
        "我只想你这次正经说",
        "我不喜欢你这样答题",
        "刚才是别人说的",
        "撤销那一条评价",
        "刚才那条意见请收回",
        "我在说别人",
        "我平时偏爱哪种答题方式",
        "先不算，只看我为什么出题",
        "这次我想要你直接回答",
        "我不想听你开玩笑",
    ]
    yield READER, f.model, (encode(samples),)
    x, _ = sample(640)
    yield gate, torch.nn.Sequential(f.gate, torch.nn.Unflatten(0, (len(x), 1))), (x,)
    yield (
        syn,
        Consolidate(f.synapses),
        (
            torch.zeros(192, 2, WIDTH),
            torch.randint(1, 5, (192, 12)).float(),
            torch.randint(-1, 2, (192, 12)).float(),
            torch.randint(1, 25, (192,)).float(),
        ),
    )
    net = Decoder(Acknowledge)
    n = len(ACTS) * len(ROLES)

    def unit(k):
        return F.one_hot(torch.arange(n) % k, k).float()

    yield (
        voice,
        net,
        (
            unit(len(ACTS)),
            unit(len(ROLES)),
            unit(len(MOODS)),
            unit(VARIANTS),
            torch.zeros(n, MAX_NAME),
            torch.randint(1, len(net.reader.alphabet), (n, 14)),
        ),
    )


def run():
    import torch_directml as dml

    torch.manual_seed(191713)
    torch.set_num_threads(1)
    dev = dml.device()
    if dev.type != "privateuseone":
        raise RuntimeError("no hardware device")
    results = {}
    for name, net, inputs in jobs():
        path = ROOT / "adapters" / (name + ".pt")
        h = digest(path)
        row = compare(net, inputs, dev)
        if digest(path) != h:
            raise RuntimeError("changed weight")
        results[name] = dict(sha256=h, parameters=sum(p.numel() for p in net.parameters()), **row)
        print(name, row, flush=True)
    report = dict(
        source=digest(Path(__file__)),
        compare=digest(ROOT / "path_gpu.py"),
        torch=str(torch.__version__),
        directml=version("torch-directml"),
        device=dml.device_name(0).strip(chr(0)),
        scope="Trained forward tensors on DirectML vs CPU. Evaluation, 12 updates and elapsed-time decay, gate logits and 14 speech steps. Date keys, encoding and final choice on host. CPU fallback warnings fail.",
        results=results,
        passed=all(row["passed"] for row in results.values()),
    )
    (ROOT / "results" / "gpu_interaction.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf8"
    )
    if not report["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    run()

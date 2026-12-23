"""Hardware check of all five trained modules, including voice conditioning."""

import json
from importlib.metadata import version
from pathlib import Path

import torch
from torch.nn import functional as F

from .concept_train import ROOT
from .continual import digest
from .dialogue_state import MAX_NAME, MOODS, ROLES
from .dialogue_voice import VARIANTS
from .impulse import MOTIVES, NAME, Impulse
from .impulse_fit import samples
from .impulse_novelty import NAME as ACTS_NAME
from .impulse_novelty import Novelty
from .impulse_voice import NAME as VOICE_NAME
from .impulse_voice import Voice
from .path_gpu import compare


class Decoder(torch.nn.Module):
    def __init__(self, model=Voice):
        super().__init__()
        self.reader = model.load()

    def forward(self, style, role, mood, variant, present, prev):
        ctx = self.reader.condition(style, role, mood, variant, present)
        return self.reader(ctx, prev)


def jobs():
    from .resonance import NAME as REVIEW
    from .resonance import Resonance
    from .resonance_fit import sample

    yield NAME, Impulse.load(), samples(288)
    yield REVIEW, Resonance.load(), sample(288)[:2]
    reader = Novelty.load()
    yield (
        ACTS_NAME,
        reader,
        (
            reader.encode(
                (
                    "你还好吗？",
                    "想聊点什么",
                    "我还想再听一听经过",
                    "我也很高兴！",
                    "今晚的风有点暖",
                    "我在。",
                    "我想听你说。",
                )
            ),
        ),
    )
    from .impulse_link import NAME as LINK
    from .impulse_link import PAIRS, LinkVoice

    net = Decoder()
    b = 48

    def one(n):
        return F.one_hot(torch.arange(b) % n, n).float()

    pair = Decoder(LinkVoice)
    yield (
        LINK,
        pair,
        (
            one(len(PAIRS)),
            torch.zeros(b, len(ROLES)),
            one(len(MOODS)),
            one(VARIANTS),
            (torch.rand(b, MAX_NAME) > 0.7).float(),
            torch.randint(1, len(pair.reader.alphabet), (b, 13)),
        ),
    )

    yield (
        VOICE_NAME,
        net,
        (
            one(len(MOTIVES)),
            torch.zeros(b, len(ROLES)),
            one(len(MOODS)),
            one(VARIANTS),
            (torch.rand(b, MAX_NAME) > 0.7).float(),
            torch.randint(1, len(net.reader.alphabet), (b, 13)),
        ),
    )


def run():
    import torch_directml as dml

    torch.manual_seed(214563)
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
        scope="Trained forward tensors on DirectML vs CPU. Voice includes condition and 13 decoder steps. Input encoding, history and final selection on host. CPU fallback warnings fail.",
        results=results,
        passed=all(row["passed"] for row in results.values()),
    )
    (ROOT / "results" / "gpu_impulse.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf8"
    )
    if not report["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    run()

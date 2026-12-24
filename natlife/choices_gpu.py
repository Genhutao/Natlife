"""Parity of the updated comprehension and speech networks on DirectML."""

import argparse
import json
from importlib.metadata import version
from pathlib import Path

import torch
from torch.nn import functional as F

from .concept_train import ROOT
from .continual import digest
from .expression import Reader, encode
from .impulse_gpu import Decoder
from .joint_turn import PHASES, JointTurn
from .joint_voice import DIRECTION_ACTS, MAX_NAME, MOODS, ROLES, VARIANTS, JointVoice
from .path_gpu import compare
from .response_attitude import Attitude


class Aligned(Reader):
    def forward(self, x):
        act, style, tags = super().forward(x)
        return act, style, tags.transpose(1, 2).contiguous()


class Speech(Decoder):
    def __init__(self, name):
        torch.nn.Module.__init__(self)
        self.reader = JointVoice.load(name)


def jobs():
    cases = [
        "要是我问你一个问题你非得答么？",
        "一定要给结果吗",
        "我不需要你一定照做",
        "你会自己做主吗",
        "我也可以拒绝啊",
        "我想听你的反应",
        "明晚能来学校接我吗",
        "我想看你会不会拒绝，先不算，八十加五",
        "想听听你怎么看这题，119-24",
        "给个准确结果，99乘18",
        "我没有催你算",
        "那再减去三",
        "再少二十",
        "姑且不算，891+223是什么题",
        "你愿不愿意动手",
        "改天再说",
        "替我照读，32/4",
        "他听我说的",
        "好，那就算吧",
        "这不就少了五个人吗",
        "之前说的那件事是真实的吗",
        "等一下我还没说完",
        "我先前有没有请你给个数字",
        "你之前怎么选的",
        "你刚才有没有请我动手",
        "先不报结果，1411+723",
        "493-35，要不要算你自己决定",
        "最后真的做完那道题了么",
    ] * len(PHASES)
    xx = encode(cases)
    name = "n1_joint_direction"
    yield (
        name,
        JointTurn.load(name),
        (xx, F.one_hot(torch.arange(len(xx)) % len(PHASES), len(PHASES)).float()),
    )
    for name, cls in (
        ("n1_expression_consistent", Aligned),
        ("n1_response_position", Attitude),
        ("n1_response_clarify", Attitude),
    ):
        yield name, cls.load(name), (xx,)
    name = "n1_joint_voice_direction"
    net = Speech(name)
    n = len(DIRECTION_ACTS) * len(ROLES)
    one = lambda k: F.one_hot(torch.arange(n) % k, k).float()
    yield (
        name,
        net,
        (
            F.one_hot(torch.arange(n) // len(ROLES), len(DIRECTION_ACTS)).float(),
            one(len(ROLES)),
            one(len(MOODS)),
            one(VARIANTS),
            (torch.rand(n, MAX_NAME) > 0.65).float(),
            torch.randint(1, len(net.reader.alphabet), (n, 16)),
        ),
    )


def run(tag):
    if not tag.isalnum():
        raise ValueError("tag")
    dst = ROOT / "results" / ("gpu_choices_" + tag + ".json")
    if dst.exists():
        raise FileExistsError(dst)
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
        scope="Trained forward tensors on DirectML vs CPU. Joint intent, modality of the request, per-character labels, and 16 recurrent speech steps. Input encoding, history and final selection on host. CPU fallback warnings fail.",
        results=results,
        passed=all(row["passed"] for row in results.values()),
    )
    dst.write_text(json.dumps(report, indent=2) + "\n", encoding="utf8")
    if not report["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--tag", required=True)
    run(parser.parse_args().tag)

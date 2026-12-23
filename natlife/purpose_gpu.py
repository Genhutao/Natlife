"""Forward parity on the actual motive, speech and episodic verification weights."""

import json
from importlib.metadata import version
from pathlib import Path

import torch
from torch.nn import functional as F

from .concept_train import ROOT
from .continual import digest
from .occasion_verify import NAME as verify_name
from .occasion_verify_model import Verifier
from .occasion_verify_model import encode as verify_ids
from .path_gpu import compare
from .purpose import PHASES, Purpose, encode
from .purpose_voice import NAME as words_name
from .purpose_voice import Voice


def jobs():
    samples = [
        "他只是想试试你的记忆",
        "你想知道我为什么问吗",
        "如果是想看看你有多快呢",
        "我就是想跟你闹着玩",
        "我问这个只是想看看你能不能听懂，先不算，16乘以18",
        "我不是在测试你的速度",
        "那你还记得我当时怎么想的吗",
        "我想知道你会不会自己决定，47加3",
        "前面的原因我收回",
        "昨天我和朋友吃了锅贴",
    ] * len(PHASES)
    name = "n1_purpose_subject"
    yield (
        name,
        Purpose.load(name),
        (encode(samples), F.one_hot(torch.arange(len(samples)) % len(PHASES), len(PHASES)).float()),
    )
    yield words_name, Voice.load(), Voice.inputs()
    from .gist import NAME as gist_name
    from .gist import Gist
    from .gist_fit import batch
    from .impulse_gpu import Decoder
    from .joint_turn import JointTurn
    from .joint_voice import ACTS, MAX_NAME, MOODS, ROLES, VARIANTS, JointVoice
    from .joint_voice import NAME as speech_name

    conversations = samples + [
        "我来教你说话可以吗",
        "我在听你说话",
        "我和你刚刚聊了哪些话题",
        "你愿意认识我吗",
        "我叫什么名字来着",
        "原来你还记得呀",
        "你能听到周围的声音吗",
    ]
    active = "n1_joint_identity"
    yield (
        active,
        JointTurn.load(active),
        (
            encode(conversations),
            F.one_hot(torch.arange(len(conversations)) % len(PHASES), len(PHASES)).float(),
        ),
    )
    yield gist_name, Gist.load(), batch(84)[0]
    net = Decoder(JointVoice)
    n = len(ACTS) * len(ROLES)

    def one(k):
        return F.one_hot(torch.arange(n) % k, k).float()

    yield (
        speech_name,
        net,
        (
            one(len(ACTS)),
            one(len(ROLES)),
            one(len(MOODS)),
            one(VARIANTS),
            (torch.rand(n, MAX_NAME) > 0.65).float(),
            torch.randint(1, len(net.reader.alphabet), (n, 16)),
        ),
    )
    yield (
        verify_name,
        Verifier.load(verify_name),
        (
            verify_ids(
                [
                    "她刚说的是哪一个人？",
                    "那天天气是晴天吗？",
                    "昨天我跟谁在新街吃的点心？",
                    "那天是不是和阿林见过面？",
                    "我们刚刚说了谁？",
                    "昨天晚上和哥哥一起吃了西红柿。",
                ]
                * 8
            ),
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
        scope="Trained forward tensors on DirectML vs CPU. Conditional phrase outputs, 16 recurrent speech steps, salience and overlap tensors are included. Input encoding, history and final selection on host. CPU fallback warnings fail.",
        results=results,
        passed=all(row["passed"] for row in results.values()),
    )
    (ROOT / "results" / "gpu_joint.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf8"
    )
    if not report["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    run()

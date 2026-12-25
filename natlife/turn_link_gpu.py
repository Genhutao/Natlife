"""Audit action, pointer and spelling scores on the same synthetic inputs."""

import torch

from .turn_link import SCHEMA, VOICE, Listener, batch, vector
from .turn_link_fit import voice_data


@torch.no_grad()
def run():
    import torch_directml as dml

    torch.set_num_threads(2)
    model = Listener.load()
    dev = dml.device(0)
    texts = [
        "今天不怎么高兴",
        "我喜欢吃柚子皮糖",
        "你话说得有点快",
        "我特别爱吃冰皮月饼",
        "那我喜欢吃什么",
        "我刚才有点难过",
        "我差一点就得了冠军",
        "我试着赢了",
        "？",
        "我希望你快还是慢",
        "他喜欢吃草莓",
    ]
    features = batch(texts)
    state = vector([("concern", "quick", "liked", "none")] * len(texts), SCHEMA)
    labels = [k for k, v in voice_data()]

    def forward(device):
        a, b = model.reader.to(device)(features.to(device), state.to(device))
        v = model.voice.to(device)(vector(labels, VOICE).to(device))
        return tuple(x.cpu() for x in (a, b, v))

    cpu = forward("cpu")
    gpu = forward(dev)
    errors = [(x - y).abs().max().item() for x, y in zip(cpu, gpu, strict=True)]
    matches = [bool(x.argmax(-1).eq(y.argmax(-1)).all()) for x, y in zip(cpu, gpu, strict=True)]
    print("device", dml.device_name(0).rstrip(chr(0)), errors, matches)
    if not all(matches) or not all(x < 0.001 for x in errors):
        raise ValueError("numeric disagreement")


if __name__ == "__main__":
    run()

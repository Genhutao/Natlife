"""Measure turn-taking on spoken Chinese separately from symbolic sequence accuracy."""

import argparse
import json
import warnings
from random import Random
from unittest.mock import patch

import torch
from torch.nn import functional as F

from .concept_train import ROOT
from .continual import digest
from .gpu_check import rotation
from .turntaking import load_floor
from .turntaking_phrases import examples

DIALOGUES = (
    (
        (
            "等我全部讲完你再回应。",
            "早上我经过南门。",
            None,
            "在路上看见个包裹。",
            "我说完了，可以回了。",
        ),
        "00001",
    ),
    (("我在听演讲，不要回复我。", None, None, "嗨，你能理解我吗？"), "0001"),
    (("我刚才不小心让弟弟闭嘴了。", "她说‘你不要回’。", "我不想把气撒在别人身上。"), "111"),
    (("咱们编段故事", "留白吧，现在一个字都别回", None, None), "1000"),
    (("这次不用讲太多，给我一个词。", None, "换个话题，想听个故事。"), "101"),
    (
        (
            "给你两段文字，等我都发过来再回。",
            "第一段讲一次跑步。",
            "第二段是一次爬山。",
            None,
            None,
            "好了，你觉得怎么样？",
        ),
        "000001",
    ),
    (("你先安静听我说说就行。", None, "小猫，你叫什么？"), "101"),
    (("先不回答，等我讲完。", "明天有风。", "算啦，换个话题吧。", "刚才我想说什么？"), "0011"),
    (
        ("我想有人听我说会儿话。", None, None, "今天我有一点难过。", "我先出去一会，不要回应。", None),
        "100100",
    ),
)


@torch.inference_mode()
def audit(name):
    torch.set_num_threads(1)
    policy = load_floor(name)
    rows = []
    for words, expected in DIALOGUES:
        state = None
        records = []
        for sentence, target in zip(words, expected, strict=True):
            cue, action, state = policy.sense(sentence, state)
            records.append(
                dict(
                    text=sentence,
                    cue=cue,
                    move=action,
                    expect=target,
                    hit=bool((action not in ("quiet", "defer")) == (target == "1")),
                )
            )
        rows.append(records)
    print(sum(int(r["hit"]) for g in rows for r in g), sum(map(len, rows)), flush=True)
    # "pass" only permits the other neural controller to choose an output. It need not send one.
    return dict(sha256=digest(ROOT / "adapters" / (name + ".pt")), decisions=rows)


@torch.inference_mode()
def parity(name):
    import neural.model as neural
    import torch_directml as dml

    from .turntaking_context import stream
    from .turntaking_train import stream as simple_stream

    model = load_floor(name)
    device = dml.device()
    rng = Random(14932)
    sentences = [x for x, _ in examples(True)]
    sensor = None
    if model.coupled:
        from .initiative_model import Openness
        from .neural_dialogue import restore
        from .timeline import batch_text
        from .voice_scope_probes import reserved

        sensor = Openness()
        sensor.load_state_dict(restore("n1_timing")["model"])
        sensor.eval()
        sentences.extend(sorted(reserved()))
    x = torch.tensor(
        [
            (
                stream(rng, 40, model.cues, model.actions)
                if "hear" in model.cues
                else simple_stream(rng, 40)
            )[0]
            for _ in range(20)
        ]
    )
    codes = F.one_hot(x, len(model.cues)).float()
    torch.set_num_threads(1)

    def forward(device):
        model.to(device)
        assert all(p.device == device for p in model.parameters())
        scores, correction = model.readouts(sentences)
        outputs = (scores.softmax(-1), *model(codes.to(device)))
        if sensor is not None:
            signal = sensor.to(device)(*batch_text(sentences, device))[0]
            outputs = (*outputs, correction, signal + correction)
        assert all(t.device == device for t in outputs)
        return tuple(x.cpu() for x in outputs)

    local = forward(torch.device("cpu"))
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message=".*will fall back to run on the CPU.*")
        with patch.object(neural, "_apply_rope", rotation(model.encoder.attn_config.head_dim, device)):
            remote = forward(device)
    errors = [float((a - b).abs().max()) for a, b in zip(local, remote, strict=True)]
    rows = []
    for idx in (0, 1, 4) if sensor is not None else (0, 1):
        a, b = local[idx], remote[idx]
        v = a.argmax(-1) == b.argmax(-1)
        rows.append(dict(total=v.numel(), same=int(v.sum())))
    print(rows, errors, flush=True)
    return dict(
        sha256=digest(ROOT / "adapters" / (name + ".pt")),
        torch=str(torch.__version__),
        device=dml.device_name(0).strip("\0"),
        rows=rows,
        errors=errors,
        passed=all(r["total"] == r["same"] for r in rows) and max(errors) < 0.01,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu", action="store_true")
    parser.add_argument(
        "--name",
        choices=(
            "n1_floor",
            "n1_floor_wide",
            "n1_exchange",
            "n1_turns",
            "n1_interval",
            "n1_handoff",
            "n1_dialogic",
            "n1_attendance",
            "n1_listening",
            "n1_participation",
        ),
        default="n1_exchange",
    )
    args = parser.parse_args()
    data = parity(args.name) if args.gpu else audit(args.name)
    path = ROOT / "results" / (("gpu_" if args.gpu else "audit_") + args.name + ".json")
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf8")
    raise SystemExit(int(not data.get("passed", True)))

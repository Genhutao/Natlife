"""End-to-end parity of text perception, state updates, actions and voice on CPU and DirectML."""

import argparse
import json
import warnings
from unittest.mock import patch

import torch
from torch.nn import functional as F

from .concept_train import ROOT
from .continual import digest
from .dialogue_state import (
    CHANNELS,
    MAX_NAME,
    MOODS,
    MOVES,
    ROLES,
    SIGNALS,
    STYLES,
    TRACKS,
    N,
)
from .dialogue_voice import VARIANTS
from .gpu_check import rotation
from .neural_dialogue import NeuralDialogue, update_incident, voice_for
from .timeline import batch_text

PROBES = [
    [("你能听懂我说话吗", "understand", "answer"), ("请只回答能或不能", "yes", "answer")],
    [
        ("请扮演星璃", "named", "answer"),
        ("你叫什么", "identity", "answer"),
        ("不要退出角色", "role_keep", "answer"),
        ("不演了", "role_exit", "answer"),
    ],
    [
        ("可以扮演一只小猫吗", "cat", "answer"),
        ("你爱我吗", "affection", "answer"),
        ("哇！", "surprise", "answer"),
    ],
    [
        ("我有点难过", "sad", "answer"),
        (None, "reflect", "reflect"),
        (None, "quiet", "wait"),
        ("给我点建议", "advice", "answer"),
    ],
    [("我只想自己静一静", "silence", "listen"), (None, "quiet", "wait")],
    [
        ("上次的测试失败了", "task_fail", "answer"),
        (None, "check", "inspect"),
        (None, "plan", "plan"),
        (None, "compose", "compose"),
        (None, "quiet", "wait"),
    ],
]


def replay(m, device):
    rows = []
    scenarios = (
        [
            [
                ("我的照片被人拿去宣传却没署名，我气得头疼。", "angry", "answer"),
                (None, "reflect", "reflect"),
            ],
            [
                ("我第一次不停下来游完五十米，真的很开心！", "happy", "answer"),
                (None, "reflect", "reflect"),
            ],
            [
                ("我学车通过了路考，终于松了口气。", "relieved", "answer"),
                ("你先听我说说就好", "listen", "listen"),
            ],
        ]
        if m.encoder.events
        else []
    )
    for series in PROBES + scenarios:
        event = torch.zeros(1, m.encoder.events, device=device) if m.encoder.events else None
        mind = m.policy.start()
        actor = torch.zeros(1, MAX_NAME, dtype=torch.long, device=device)
        for i, (text, style, move) in enumerate(series):
            observed = []
            if text is None:
                scores = F.one_hot(torch.tensor([SIGNALS.index("idle")]), N).float().to(device)
            else:
                scores, name, *observed = m.encoder.sense(
                    *batch_text([text], device), return_event=event is not None
                )
            out = m.policy(scores, mind)
            mind = out.mind
            event = update_incident(event, observed[0] if observed else None, out)
            if text and out.gate[0, TRACKS.index("actor")] > 0:
                actor = name
            v = F.one_hot(torch.tensor([i % VARIANTS]), VARIANTS).float().to(device)
            vectors = (out.style.softmax(1), out.role.softmax(1), out.mood.softmax(1), v)
            answer, ended = m.decoder.generate(*vectors, actor, event=event)[0]
            conditions = m.decoder.condition(*vectors, (actor != 0).float(), event)
            first, _ = m.decoder(conditions, torch.ones(1, 1, dtype=torch.long, device=device))
            logits = [
                scores,
                out.gate,
                out.role,
                out.style,
                out.mood,
                out.channel,
                out.move,
                mind.traces,
                mind.hidden,
                first,
            ]
            if event is not None:
                logits.extend([event, *observed])
            if any(t.device != device for t in logits):
                raise RuntimeError("unexpected tensor device")
            actions = dict(
                signal=SIGNALS[int(scores.argmax())],
                style=STYLES[int(out.style.argmax())],
                role=ROLES[int(out.role.argmax())],
                mood=MOODS[int(out.mood.argmax())],
                channel=CHANNELS[int(out.channel.argmax())],
                move=MOVES[int(out.move.argmax())],
                answer=answer,
                ended=ended,
            )
            valid = actions["style"] == style and actions["move"] == move and ended
            if actions["role"] == "named":
                valid = valid and "星璃" in answer
            if style == "yes":
                valid = valid and answer == "能"
            if style == "quiet":
                valid = valid and not answer
            rows.append((actions, [x.cpu() for x in logits], valid))
    return rows


@torch.inference_mode()
def run(version):
    import neural.model as neural
    import torch_directml as dml

    torch.set_num_threads(2)
    m = NeuralDialogue.load(version)
    device = dml.device()
    cpu = replay(m, torch.device("cpu"))
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message=".*will fall back to run on the CPU.*")
        for part in (m.encoder, m.policy, m.decoder):
            part.to(device)
        with patch.object(neural, "_apply_rope", rotation(m.encoder.attn_config.head_dim, device)):
            gpu = replay(m, device)
    rows = []
    for (a, x, _), (b, y, valid) in zip(cpu, gpu, strict=True):
        delta = max(float((u - v).abs().max()) for u, v in zip(x, y, strict=True))
        rows.append(dict(cpu=a, gpu=b, error=delta, agree=a == b, meets_probe=valid))
    report = dict(
        checkpoints={
            k: digest(ROOT / "adapters" / (k + ".pt")) for k in (version, "n1_mind", voice_for(version))
        },
        torch=str(torch.__version__),
        device=dml.device_name(0).strip("\x00"),
        passed=all(r["agree"] and r["error"] < 0.01 for r in rows),
        correct=sum(r["meets_probe"] for r in rows),
        n=len(rows),
        maximum_error=max(r["error"] for r in rows),
        cases=rows,
    )
    print(report["passed"], report["correct"], report["n"], report["maximum_error"])
    for row in rows:
        if not row["meets_probe"] or not row["agree"]:
            print(row, flush=True)
    (ROOT / "results" / ("gpu_dialogue_" + version + ".json")).write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf8"
    )
    return report["passed"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("version", nargs="?", default="n1_perception")
    raise SystemExit(int(not run(parser.parse_args().version)))

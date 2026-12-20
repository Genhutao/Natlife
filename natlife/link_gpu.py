"""Verify DirectML spans, cross-event weighting, abstention, source tags and decoded payload."""

import argparse
import json
import warnings
from unittest.mock import patch

import torch

from .concept_train import ROOT
from .continual import digest
from .gpu_check import rotation
from .link_audit import CASES, EPISODES, day
from .link_readout import load_association
from .trace_memory import Timeline, load_timeline


@torch.inference_mode()
def compare(encoder_name="n1_bridge"):
    import neural.model as neural
    import torch_directml as dml

    torch.set_num_threads(2)
    calendar = load_timeline()
    assoc = load_association(calendar, encoder_name=encoder_name)
    probes = [(None, q, want, refs) for q, want, refs in CASES] + [
        ("24天前中午我吃的是什么？", "那天我跟程雨一起的。", "冰粉", [2]),
        ("24天前中午我吃的是什么？", "那天我跟程语一起的。", None, []),
        ("24天前我晚餐吃了啥？", "给你个提示，我去了海洋馆。", "豆腐脑", [1, 3]),
        ("24天前中午我吃的是什么？", "我说的是去图书馆的那天。", None, []),
    ]

    def replay(device):
        session = Timeline(calendar)
        for i, text in EPISODES:
            session.record(text, day(i))
        outs = []
        for question, q, want, refs in probes:
            x = assoc.parse(q)
            pending = (
                assoc.pending(calendar.event(question), day(24), len(EPISODES) + 1) if question else None
            )
            request = assoc.query(x, pending, day(24), len(EPISODES) + 2)
            values = [x.kind, x.target, x.key, x.value, x.peer]
            if request is not None:
                scores, _, _, features = assoc.inspect(calendar, session.state, day(24), request)
                values.extend((scores, features))
            ans = assoc.recall(session, request, day(24))
            if any(tensor.device != device for tensor in values):
                raise RuntimeError("unexpected device")
            outs.append((ans, [x.cpu() for x in values]))
        return outs, session.state.weights.cpu()

    cpu, a = replay(torch.device("cpu"))
    device = dml.device()
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message=".*will fall back to run on the CPU.*")
        calendar.to(device)
        assoc.to(device)
        if any(p.device != device for m in (calendar, assoc) for p in m.parameters()):
            raise RuntimeError("wrong parameter device")
        with patch.object(neural, "_apply_rope", rotation(assoc.encoder.attn_config.head_dim, device)):
            gpu, b = replay(device)
    cases = []
    for (question, q, want, refs), (left, x), (right, y) in zip(probes, cpu, gpu, strict=True):
        error = max(float((u - v).abs().max()) for u, v in zip(x, y, strict=True))
        correct = want == right["token"] and refs == right["sources"]
        parity = all(left[k] == right[k] for k in ("token", "sources", "age"))
        cases.append(
            dict(
                previous=question,
                query=q,
                want=want,
                sources=refs,
                cpu=left,
                gpu=right,
                correct=correct,
                parity=parity,
                error=error,
            )
        )
    diff = float((a - b).abs().max())
    passed = diff < 0.01 and all(c["parity"] and c["error"] < 0.01 for c in cases)
    report = dict(
        weights={
            k: digest(ROOT / "adapters" / (k + ".pt"))
            for k in (
                "n1_contrast",
                "n1_cue",
                *(
                    ("n1_focused_link", "n1_calendar_route")
                    if encoder_name == "n1_bond"
                    else (encoder_name,)
                ),
                "n1_link_match",
            )
        },
        device=dml.device_name(0).strip("\0"),
        torch=str(torch.__version__),
        weight_error=diff,
        correct=sum(c["correct"] for c in cases),
        n=len(cases),
        passed=passed,
        cases=cases,
    )
    print(passed, report["correct"], len(cases), diff, max(c["error"] for c in cases))
    (ROOT / "results" / ("gpu_" + encoder_name + ".json")).write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf8"
    )
    return passed


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--encoder-name",
        default="n1_bridge",
        choices=["n1_bridge", "n1_calendar_route", "n1_social_link", "n1_focused_link", "n1_bond"],
    )
    raise SystemExit(int(not compare(**vars(parser.parse_args()))))

"""Verify direction, recent scene attention and utterance decoding on DirectML."""

import argparse
from importlib.metadata import version
from itertools import product
from pathlib import Path

import torch

from .concept_train import ROOT
from .continual import digest
from .native_trace_fit import write_report
from .path_gpu import compare
from .role_goal_plan import vector
from .word_contrast import CONTEXT, inputs
from .word_contrast import WORDS as SPEECH
from .word_contrast import Contrast as Gesture
from .word_contrast_cases import items
from .word_contrast_request import NAME
from .word_gesture_fit import CONDITIONS, held


@torch.inference_mode()
def run(tag):
    import torch_directml as dml

    if not tag.isalnum():
        raise ValueError(tag)
    path = ROOT / "results" / ("gpu_word_contrast_" + tag + ".json")
    if path.exists():
        raise FileExistsError(path)
    torch.set_num_threads(1)
    torch.manual_seed(54513)
    device = dml.device()
    if device.type != "privateuseone":
        raise RuntimeError("no device")

    def hashes():
        return {k: digest(ROOT / "adapters" / (k + ".pt")) for k in (NAME,)}

    initial = hashes()
    texts = [t for t, _ in held()] + [t for t, *_ in items()]
    ctx = vector(CONDITIONS, CONTEXT)
    model = Gesture.load(NAME)
    result = {}
    for k, m, args in (
        ("net", model.net, (*inputs(texts * len(ctx)), ctx.repeat_interleave(len(texts), 0))),
        ("voice", model.voice, (vector(product(*SPEECH), SPEECH),)),
    ):
        row = compare(m, args, device)
        print(k, row, flush=True)
        result[k] = dict(parameters=sum(p.numel() for p in m.parameters()), **row)
    if initial != hashes():
        raise RuntimeError("changed weights")
    report = dict(
        device=dml.device_name(0).strip(chr(0)),
        torch=str(torch.__version__),
        directml=version("torch-directml"),
        inputs=len(texts) * len(ctx),
        weights=initial,
        sources={
            k: digest(ROOT / k)
            for k in (
                "word_contrast.py",
                "word_contrast_request.py",
                "word_contrast_cases.py",
                "word_gesture.py",
                "word_gesture_fit.py",
                "word_gesture_refine.py",
                "word_gesture_brief.py",
                "word_gesture_cases.py",
                "word_exchange.py",
                Path(__file__).name,
                "path_gpu.py",
            )
        },
        scope="DirectML and CPU numerical and decision parity. Clause tagger, direction and speech on fixed synthetic inputs. Tagger includes padding positions. The active event and recent evidence are selected on the host.",
        results=result,
        passed=all(row["passed"] for row in result.values()),
    )
    write_report(path, report)
    if not report["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--tag", required=True)
    run(**vars(p.parse_args()))

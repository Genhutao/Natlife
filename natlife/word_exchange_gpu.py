"""Verify heads, short acoustic units, movement preferences and replies on DirectML."""

import argparse
from importlib.metadata import version
from itertools import product
from pathlib import Path

import torch

from .concept_train import ROOT
from .continual import digest
from .moment import inputs
from .native_trace_fit import write_report
from .path_gpu import compare
from .role_goal_plan import vector
from .word_acting import NAME as ACT
from .word_acting import VOCAB, Actor
from .word_acting_fit import examples
from .word_exchange import NAME, ORIGINS, Exchange, focus
from .word_exchange_cases import held
from .word_sound_units import NAME as PHONES
from .word_sound_units import Units


@torch.inference_mode()
def run(tag):
    import torch_directml as dml

    if not tag.isalnum():
        raise ValueError(tag)
    path = ROOT / "results" / ("gpu_word_exchange_" + tag + ".json")
    if path.exists():
        raise FileExistsError(path)
    torch.set_num_threads(1)
    torch.manual_seed(54513)
    device = dml.device()
    if device.type != "privateuseone":
        raise RuntimeError("no device")

    def hashes():
        return {k: digest(ROOT / "adapters" / (k + ".pt")) for k in (ACT, NAME, PHONES)}

    initial = hashes()
    texts = [t for t, _ in held()]
    ctx = torch.tensor(
        [focus(c, s, q) for c, s, q in product((0, 1), ORIGINS, (0, 1))], dtype=torch.float32
    )
    reader = Exchange.load()
    actor = Actor.load()
    unit = Units.load()
    frames = examples(1536)[0]
    result = {}
    for k, m, args in (
        ("reader", reader, (*inputs(texts * len(ctx)), ctx.repeat_interleave(len(texts), 0))),
        ("units", unit, (unit.encode(texts),)),
        ("movement", actor.policy, (frames,)),
        ("voice", actor.voice, (vector(product(*VOCAB), VOCAB),)),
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
                "word_exchange.py",
                "word_exchange_cases.py",
                "word_acting.py",
                "word_phonation.py",
                "word_sound_units.py",
                "word_acting_fit.py",
                Path(__file__).name,
                "path_gpu.py",
            )
        },
        scope="DirectML and CPU numerical and decision parity. Affective values are continuous, actions are discrete. Binding, input normalization, scene evolution and delivery remain on the host.",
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

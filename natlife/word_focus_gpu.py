"""Parity of word-use classification, operand endpoints and the voice on DirectML."""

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
from .word_focus import PHRASES, TOPICS
from .word_focus import Focus as Words
from .word_focus import Speech as Voice
from .word_focus_carry import NAME
from .word_focus_cases import prompts
from .word_use_course import examples


def run(tag, name=NAME):
    import torch_directml as dml

    if not tag.isalnum() or not name.replace("_", "").isalnum():
        raise ValueError("bad option")
    path = ROOT / "results" / ("gpu_word_focus_" + tag + ".json")
    if path.exists():
        raise FileExistsError(path)
    torch.set_num_threads(1)
    device = dml.device()
    if device.type != "privateuseone":
        raise RuntimeError("no device")
    ck = ROOT / "adapters" / (name + ".pt")
    h = digest(ck)
    texts = [t for t, a, w in (*examples(), *prompts())]
    context = torch.eye(2).repeat_interleave(len(texts), 0)
    reader = Words.load(name)
    voice = Voice.load(name)
    result = {}
    for k, m, args in (
        ("links", reader.link, (reader.link.features(product(TOPICS, repeat=2)),)),
        ("reader", reader, (*inputs(texts * 2), context)),
        ("voice", voice, (vector(product(*PHRASES), PHRASES),)),
    ):
        row = compare(m, args, device)
        print(k, row, flush=True)
        result[k] = dict(parameters=sum(p.numel() for p in m.parameters()), **row)
    if digest(ck) != h:
        raise RuntimeError("weights changed")
    report = dict(
        device=dml.device_name(0).strip(chr(0)),
        torch=str(torch.__version__),
        directml=version("torch-directml"),
        inputs=len(texts) * 2,
        name=name,
        sha256=h,
        source=digest(Path(__file__)),
        compare=digest(ROOT / "path_gpu.py"),
        scope="Semantic agreement head and reader with and without a supported sound. Includes attention and pointer heads. Character input, previous role, memory lookup and final selection remain on the host.",
        results=result,
        passed=all(row["passed"] for row in result.values()),
    )
    write_report(path, report)
    if not report["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--name", default=NAME)
    cli.add_argument("--tag", required=True)
    run(**vars(cli.parse_args()))

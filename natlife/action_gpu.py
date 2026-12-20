"""Check recurrent focus, trace attention and every readout on DirectML."""

import json
import random
import warnings

import torch

from .action_lessons import batch
from .action_model import load_agency
from .concept_train import ROOT
from .continual import digest


@torch.inference_mode()
def check(name="n1_agency"):
    import torch_directml as dml

    torch.set_num_threads(1)
    cpu = load_agency(name)
    device = dml.device()
    rng = random.Random(212032)
    rows = []
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message=".*will fall back to run on the CPU.*")
        gpu = load_agency(name).to(device)
        if any(p.device != device for p in gpu.parameters()):
            raise RuntimeError("unsupported device")
        for n, length in ((1, 8), (16, 16), (24, 24), (8, 32), (4, 48)):
            x, y, source = batch(rng, n, length, heldout=True)
            a, b = cpu(x), gpu(x.to(device))
            errors = []
            for left, right in zip(
                (*a.answers, a.evidence, a.mix, a.features),
                (*b.answers, b.evidence, b.mix, b.features),
                strict=True,
            ):
                if right.device != device:
                    raise RuntimeError("unexpected CPU tensor")
                errors.append(float((right.cpu() - left).abs().max()))
            predictions = b.choices().cpu()
            pointers = b.evidence.argmax(-1).cpu()
            whole = (predictions == y).all(-1)
            identical = (a.choices() == predictions).all(-1)
            link_match = (a.evidence.argmax(-1) == pointers).all(-1)
            rows.append(
                dict(
                    rows=n,
                    length=length,
                    total=n * length,
                    answer_correct=int(whole.sum()),
                    same=int(identical.sum()),
                    same_sources=int(link_match.sum()),
                    source_correct=int((pointers == source + 1).all(-1).sum()),
                    max_error=max(errors),
                )
            )
            print(rows[-1], flush=True)
    passed = all(x["same"] == x["same_sources"] == x["total"] and x["max_error"] < 0.01 for x in rows)
    record = dict(
        sha256=digest(ROOT / "adapters" / (name + ".pt")),
        device=dml.device_name(0).strip("\0"),
        torch=str(torch.__version__),
        passed=passed,
        cases=rows,
    )
    (ROOT / "results" / ("gpu_" + name + ".json")).write_text(
        json.dumps(record, indent=2), encoding="utf8"
    )
    return passed


if __name__ == "__main__":
    raise SystemExit(int(not check()))

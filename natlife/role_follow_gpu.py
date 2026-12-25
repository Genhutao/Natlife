"""Compare the deployed role decisions to DirectML, including calibrated willingness."""

from argparse import ArgumentParser
from importlib.metadata import version
from pathlib import Path
from random import Random

import torch

from .path_gpu import compare
from .role_follow import NAME, VOICE, Follow, batch, vector
from .role_follow_fit import ROOT, digest, draw, write_report
from .role_follow_voice import phrases


@torch.inference_mode()
def run(tag):
    import torch_directml as dml

    if not tag.isalnum():
        raise ValueError("tag")
    dst = ROOT / "results" / ("gpu_role_follow_" + tag + ".json")
    if dst.exists():
        raise FileExistsError(dst)
    torch.set_num_threads(1)
    dev = dml.device()
    if dev.type != "privateuseone":
        raise ValueError("missing GPU")
    path = ROOT / "adapters" / (NAME + ".pt")
    before = digest(path)
    net = Follow.load()
    r = Random(29407)
    inputs = batch([draw(r) for _ in range(1600)])
    codes = vector([k for k, v in phrases()], VOICE)
    policy = compare(net.net, (inputs,), dev)
    voice = compare(net.voice, (codes,), dev)
    # The propensity is a scalar. Argmax of a single value is uninformative.
    raw = net.net.cpu()(inputs)[1].sigmoid().flatten()
    gpu = net.net.to(dev)(inputs.to(dev))[1].sigmoid().cpu().flatten()
    cutoff = torch.tensor([r.random() for _ in range(len(raw))])
    disagreement = int((raw.ge(cutoff) != gpu.ge(cutoff)).sum())
    error = float((raw - gpu).abs().max())
    if before != digest(path):
        raise ValueError("checkpoint drift")
    passed = policy["passed"] and voice["passed"] and not disagreement and error < 0.0004
    write_report(
        dst,
        dict(
            device=dml.device_name(0).strip(chr(0)),
            weights=before,
            torch=str(torch.__version__),
            directml=version("torch-directml"),
            sources={
                k: digest(ROOT / k)
                for k in (
                    "role_follow.py",
                    "role_follow_fit.py",
                    "role_follow_voice.py",
                    "path_gpu.py",
                    Path(__file__).name,
                )
            },
            states=len(raw),
            lines=len(codes),
            policy=policy,
            voice=voice,
            readiness_error=error,
            threshold_disagreements=disagreement,
            passed=passed,
            scope="Numerical and top-decision parity on role features and generation. Same scalar threshold per pair, no tokens from private conversations.",
        ),
    )
    print(passed, policy, voice, error, disagreement)
    if not passed:
        raise SystemExit(1)


if __name__ == "__main__":
    p = ArgumentParser()
    p.add_argument("--tag", required=True)
    run(**vars(p.parse_args()))

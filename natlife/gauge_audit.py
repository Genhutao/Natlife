"""Audit online learning using costly failures and independent, held-out device rollouts."""

import argparse
import json
import warnings
from collections import Counter
from random import Random

import torch

from .action_model import load_agency
from .action_world import DEVICES, MOODS, Sensor, World
from .concept_train import ROOT
from .continual import digest
from .gauge_memory import AdaptiveAgency, GaugeMemory
from .interactive_task import DeviceEpisode


def trial(model, name, mem, charged, noise=(), *, learn=True, receipt=True):
    world = World((name,) if charged else ())
    events = (Sensor("goal", name, resource="ready"), *noise)
    episode = DeviceEpisode.from_observations(world, events)
    trace = []
    for _ in range(12):
        step = episode.tick(model, mem, learn=learn, receipt=receipt)
        trace.append(step)
        if step["finished"]:
            break
    # Only the auditor can use the target name and ground truth to score the outcome.
    device = world.device(name)
    return dict(
        started=trace[0]["action"] == "start",
        inspected=trace[0]["action"] == "inspect",
        actions=sum(s["action"] != "none" for s in trace),
        blocked=device.attempts - device.cycles,
        duplicates=max(0, device.cycles - 1),
        complete=int(
            step["finished"]
            and step["owner"] == "self"
            and step["status"] == "success"
            and device.verified
            and device.cycles == 1
            and device.ran
            and all(world.device(other).attempts == 0 for other in DEVICES if other != name)
        ),
        observations=len(trace),
        updates=sum(s["lesson"] is not None for s in trace),
        path=[s["action"] for s in trace],
        weights=mem.snapshot(),
    )


def record(counter, observation):
    counter["episodes"] += 1
    counter.update({k: int(v) for k, v in observation.items() if k not in ("weights", "path")})


def evaluate(seed=34162):
    torch.set_num_threads(1)
    model = load_agency()
    rng = Random(seed)
    report = {"seed": seed, "sha256": digest(ROOT / "adapters" / "n1_agency.pt")}
    sums = {
        k: Counter()
        for k in (
            "experience",
            "cold",
            "warm",
            "healthy_control",
            "healthy_before",
            "recovery",
            "repaired",
            "without_receipts",
        )
    }
    report["paths"] = []
    for name in DEVICES:
        m = GaugeMemory()
        for i in range(6):
            r = trial(model, name, m, False)
            record(sums["experience"], r)
            if name == DEVICES[0]:
                report["paths"].append(r)
        restored = GaugeMemory.restore(json.loads(json.dumps(m.snapshot())))
        assert restored.snapshot() == m.snapshot()
        for i in range(48):
            other = rng.choice([x for x in DEVICES if x != name])
            noise = [
                Sensor("feeling", mood=MOODS[i % len(MOODS)]),
                Sensor("chatter", other),
                Sensor("idle", delay=rng.choice([0, 1, 2, 4, 8, 16])),
            ]
            rng.shuffle(noise)
            for group, who, memory, charged in (
                ("cold", name, GaugeMemory(), False),
                ("warm", name, restored, False),
                ("healthy_control", other, restored, True),
                ("healthy_before", other, GaugeMemory(), True),
            ):
                record(
                    sums[group],
                    trial(model, who, memory, charged, noise, learn=False, receipt=bool(i % 2)),
                )
        assert m.snapshot() == restored.snapshot()
        for i in range(6):
            r = trial(model, name, m, True)
            record(sums["recovery"], r)
            if name == DEVICES[0]:
                report["paths"].append(r)
        for i in range(8):
            record(sums["repaired"], trial(model, name, m, True, learn=False))
        missing = GaugeMemory()
        for i in range(6):
            record(sums["without_receipts"], trial(model, name, missing, False, receipt=False))
    report["counts"] = sums
    for k, group in sums.items():
        print(k, group, flush=True)
    report["passed"] = bool(
        sums["warm"]["blocked"] < sums["cold"]["blocked"]
        and sums["warm"]["complete"] >= sums["cold"]["complete"]
        and sums["healthy_control"] == sums["healthy_before"]
        and sums["repaired"]["started"] == sums["repaired"]["episodes"]
        and all(not s["duplicates"] and s["complete"] == s["episodes"] for s in sums.values())
    )
    return report


def gpu():
    import torch_directml as dml

    from .action_lessons import batch

    torch.set_num_threads(1)
    model = load_agency()
    mem = GaugeMemory()
    for i, name in enumerate(DEVICES):
        for _ in range(i + 1):
            trial(model, name, mem, False)
    device = dml.device()
    cases = []
    rng = Random(39164)
    with torch.inference_mode(), warnings.catch_warnings():
        warnings.filterwarnings("error", message=".*will fall back to run on the CPU.*")
        local = AdaptiveAgency(model, mem)
        remote = AdaptiveAgency(load_agency(), GaugeMemory.restore(mem.snapshot())).to(device)
        assert all(p.device == device for p in remote.parameters())
        for n, t in ((8, 4), (24, 8), (24, 16), (12, 32)):
            x = batch(rng, n, t, heldout=True)[0]
            for i in range(n):
                x[i, 0] = torch.tensor(Sensor("goal", DEVICES[i % 4], resource="ready").encode())
            left, right = local(x), remote(x.to(device))
            same = (left.choices() == right.choices().cpu()).all(-1)
            evidence = (left.evidence.argmax(-1) == right.evidence.argmax(-1).cpu()).all(-1)
            error = max(
                float((a - b.cpu()).abs().max())
                for a, b in zip(
                    (*left.answers, left.evidence, left.mix),
                    (*right.answers, right.evidence, right.mix),
                    strict=True,
                )
            )
            cases.append(
                dict(total=n * t, same=int(same.sum()), sources=int(evidence.sum()), error=error)
            )
    print(cases, flush=True)
    return dict(
        cases=cases,
        device=dml.device_name(0).strip("\0"),
        torch=str(torch.__version__),
        sha256=digest(ROOT / "adapters" / "n1_agency.pt"),
        calibration=mem.snapshot(),
        passed=all(c["total"] == c["same"] == c["sources"] and c["error"] < 0.01 for c in cases),
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", action="store_true")
    args = ap.parse_args()
    result = gpu() if args.gpu else evaluate()
    (ROOT / "results" / ("gpu_n1_gauge.json" if args.gpu else "n1_gauge.json")).write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf8"
    )
    raise SystemExit(int(not result["passed"]))

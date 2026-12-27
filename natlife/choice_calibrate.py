"""Calibrate a single consolidated reader on replay and changed contexts.

Only adapter weights are combined. There is no parallel model at inference.
Calibration and its failure examples remain development evidence.
"""

import json
from pathlib import Path
from random import Random

import torch

from .concept_train import ROOT
from .continual import digest
from .expression import LIMIT, encode
from .joint_shared_fit import dataset
from .joint_turn import EXTENDED, JointTurn
from .joint_turn_fit import pack
from .purpose import PHASES
from .response_attitude import ACTS, Attitude
from .response_attitude_fit import sample
from .response_retention_fit import course
from .response_scope_fit import examples
from .response_tone_fit import tones


def mix(sources, weights):
    if len(weights) != len(sources) or abs(sum(weights) - 1) > 1e-5 or min(weights) < 0:
        raise ValueError("bad weights")
    blobs = [s.state_dict() for s in sources]
    return {k: sum(w * b[k] for w, b in zip(weights, blobs, strict=True) if w > 0) for k in blobs[0]}


def orientation(r):
    dataset0 = dataset(523448)
    groups = []
    for items, test in dataset0:
        pairs = [(k, v) for k, v in items.items() if k[0] in test]
        groups.append(pack(r.sample(pairs, min(len(pairs), 840)), EXTENDED))
    return groups


def response(r):
    groups = []
    for gen in [
        list(sample(r) for _ in range(4200)),
        list(v for _ in range(560) for v in tones(r)),
        list(v for _ in range(290) for v in examples(r)),
        list(course(r)),
    ]:
        rows = list({s: k for s, k in gen if 0 < len(s) <= LIMIT}.items())
        rows = r.sample(rows, min(1600, len(rows)))
        groups.append(
            (encode([s for s, k in rows]), None, torch.tensor([ACTS.index(k) for s, k in rows])[:, None])
        )
    return groups


@torch.inference_mode()
def evaluate(model, groups):
    result = []
    for x, u, y in groups:
        prob = []
        for lo in range(0, len(y), 160):
            z = x[lo : lo + 160]
            z = z[:, : int(z.ne(0).sum(1).max())]
            out = (model(z),) if u is None else model(z, u[lo : lo + 160])
            prob.append(
                torch.stack(
                    [
                        q.softmax(-1).gather(1, y[lo : lo + 160, i, None])[:, 0]
                        for i, q in enumerate(out)
                    ],
                    1,
                )
            )
        p = torch.cat(prob)
        result.append(
            dict(
                n=len(x),
                confident=int((p.amin(1) >= 0.965).sum()),
                loss=round(float(-p.clamp_min(1e-9).log().sum(1).mean()), 6),
            )
        )
    return result


def run(kind, names, tag, sets, model, candidates, seed):
    path = ROOT / "adapters" / (tag + ".pt")
    log = ROOT / "results" / ("train_" + tag + ".json")
    if path.exists() or log.exists():
        raise FileExistsError(tag)
    r = Random(seed)
    groups = sets(r)
    nets = [model.load(n) for n in names]
    target = model(EXTENDED).eval() if model is JointTurn else model().eval()
    reports = []

    def objective(result):
        # Balance the original capability groups against the new lessons.
        f = [v["loss"] + 0.35 * (1 - v["confident"] / v["n"]) for v in result]
        return sum(f[:-1]) / (len(f) - 1) * 0.64 + f[-1] * 0.36

    for weights in candidates:
        target.load_state_dict(mix(nets, weights))
        result = evaluate(target, groups)
        score = objective(result)
        reports.append(dict(score=score, weights=weights, result=result))
        print(tag, weights, round(score, 6), flush=True)
    schema = (EXTENDED, PHASES) if model is JointTurn else ACTS
    chosen = min(reports, key=lambda x: x["score"])
    target.load_state_dict(mix(nets, chosen["weights"]))
    with path.open("xb") as f:
        torch.save(dict(model=target.state_dict(), schema=schema), f)
    with log.open("x", encoding="utf8") as f:
        json.dump(
            dict(
                scope="Calibration only. Fresh draws from related grammars may recur, these are not blind evaluation scores.",
                task=kind,
                seed=seed,
                candidates=reports,
                selected=chosen,
                parents={n: digest(ROOT / "adapters" / (n + ".pt")) for n in names},
                source=digest(Path(__file__)),
                sha256=digest(path),
                params=sum(p.numel() for p in target.parameters()),
            ),
            f,
            indent=2,
        )
        f.write("\n")


def calibrate(only_joint=False):
    torch.set_num_threads(2)
    torch.manual_seed(823173)
    grid = [(i / 4, j / 4, 1 - (i + j) / 4) for i in range(5) for j in range(5 - i)]
    if not only_joint:
        run(
            "attitude",
            ["n1_response_attitude_tone", "n1_response_deliberate", "n1_response_retention"],
            "n1_response_calibrated",
            response,
            Attitude,
            grid,
            54261,
        )
    run(
        "situated",
        ["n1_joint_retained", "n1_joint_shared", "n1_joint_volition"],
        "n1_joint_calibrated",
        orientation,
        JointTurn,
        grid,
        245381,
    )


if __name__ == "__main__":
    calibrate()

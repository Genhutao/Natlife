"""Ablate exclusion from absent observations with a whole factor pair held out.

Both arms share all learned weights, the input role predictor and the candidate
ranking. They differ only in nonlocal path constraints. Byte-identical programs
for the same prompt share a single post-seal verdict, never across prompts.
"""

import argparse
import json
from collections import defaultdict
from dataclasses import asdict
from random import Random

import torch
from torch.nn import functional as F

from . import compositional_stage_course as dag
from . import compositional_trajectory_windows as windows
from .compositional_trajectory import Trajectory, decode, project, train
from .compositional_trajectory_run import FILES, ROOT, STORE, check, manifests, summary
from .compositional_trajectory_validate import verified
from .construct_flow import read_before_write
from .continual import digest
from .induction_codec import signature
from .induction_eval import commit, public_statements
from .induction_rank import interface
from .program_provenance import Provenance, fingerprint, known, structural

MODEL = STORE / "compositional_trajectory_transfer.pt"
SEAL = STORE / "compositional_trajectory_transfer_sealed.json"
DETAIL = STORE / "compositional_trajectory_transfer_details.json"
REPORT = ROOT / "results/compositional_trajectory_transfer.json"
NAMES = ("strict", "mutual")
ADDITIONS = (
    "compositional_trajectory_transfer.py",
    "compositional_trajectory_validate.py",
    "compositional_trajectory_windows.py",
    "induction_interface.py",
    "induction_rank.py",
    "construct_flow.py",
)
SEEDS = dict(held=8593, wording=1087, fixed=1729)


def mutual(graph):
    """Retain exact co-occurrence ties. Absence alone no longer proves incompatibility."""
    masks = graph["required"]
    symmetric = [
        sum(1 << j for j, other in enumerate(masks) if mask & (1 << j) and other & (1 << i))
        for i, mask in enumerate(masks)
    ]
    return dict(graph, required=symmetric, excluded=[0] * len(masks))


def pointer(rows):
    pool = defaultdict(list)
    for q, source, _ in rows:
        pool[source].append(q)
    observed = [(s, qs) for s, qs in pool.items() if int(structural(s), 16) % 10]
    return interface(dict(training=fingerprint(json.dumps(observed, ensure_ascii=False))))


def metadata(old):
    _, info = pointer(old)
    return dict(
        upstream=manifests(old),
        windows=verified(),
        files={p: digest(ROOT / p) for p in (*FILES, *ADDITIONS)},
        seeds=SEEDS,
        role_model=info["sha256"],
        role_training=info["training"],
    )


def prompts():
    rng = Random(SEEDS["wording"])
    held = [rng.choice(windows.descriptions(s)) for s in windows.split(True)]
    check(len(set(held)) == len(held) == 48, "wrong held set")
    return public_statements()[:20] + held


def records(old):
    return old + list(dag.training()) + list(windows.rows())


def fit(old):
    info = metadata(old)
    net, stats = train(records(old))
    tmp = MODEL.with_suffix(".pending")
    torch.save(dict(net=asdict(net), info=info, stats=stats), tmp)
    tmp.replace(MODEL)
    print("trained", stats, flush=True)


def choose(model, ranks, text, count, role):
    choices = []
    for i in ranks.argsort(descending=True).tolist()[:6]:
        graph = model.graphs[i]
        scores = project(graph["emission"], [text])[0].tolist()
        candidate, _ = decode(graph, scores)
        if not candidate or read_before_write(candidate):
            continue
        argc, flags = signature(candidate)
        weight = float(ranks[i])
        arity = float(count.log_softmax(-1)[argc - 1])
        usage = float(F.binary_cross_entropy_with_logits(role, torch.tensor(flags, dtype=torch.float)))
        choices.append((weight + 0.07 * arity - 0.10 * usage, i, candidate))
    _, i, source = max(choices, default=(0.0, -1, ""))
    return dict(question_sha256=fingerprint(text), answer=source, diag=dict(graph=i))


@torch.inference_mode()
def seal(old):
    if SEAL.exists():
        raise FileExistsError("already sealed; use --step judge or --step audit")
    stamp = digest(MODEL)
    saved = torch.load(MODEL, weights_only=True, map_location="cpu")
    check(saved["info"] == metadata(old), "changed training manifest")
    texts = prompts()
    net, _ = pointer(old)
    count, role, _ = net.infer(texts)
    model = Trajectory(**saved["net"])
    ranks = project(model.router, texts)
    modified = Trajectory(model.router, [mutual(g) for g in model.graphs])
    submissions = {}
    for arm, branch in zip(NAMES, (model, modified), strict=True):
        submissions[arm] = [
            choose(branch, r, q, c, t) for q, r, c, t in zip(texts, ranks, count, role, strict=True)
        ]
        print("generated", arm, len(texts), flush=True)
    check(stamp == digest(MODEL), "changed checkpoint")
    data = dict(checkpoint=stamp, info=saved["info"], stats=saved["stats"], submissions=submissions)
    print("sealed", commit(SEAL, data), flush=True)


def isolated(out, suite, screen, stamp):
    from .construct_eval import judge as offline

    report = {}
    offline(out, report, suite, stamp)
    check(
        report["source"] == stamp
        and report["attempts"] == 1
        and not report["complexity_checked"]
        and report["pyodide"] == "0.27.7",
        "changed judge",
    )
    for result, (q, prompt, _, _) in zip(report["cases"], suite, strict=True):
        result["origin"] = screen.check(q, prompt, result["answer"])
    return report["cases"]


def judge(old, audit=False):
    from .induction_audit import family
    from .induction_eval import cases

    stamp = digest(SEAL)
    data = json.loads(SEAL.read_text(encoding="utf8"))
    saved = torch.load(MODEL, weights_only=True, map_location="cpu")
    check(data["info"] == metadata(old) == saved["info"], "changed inputs")
    check(data["checkpoint"] == digest(MODEL) and data["stats"] == saved["stats"], "changed model")
    texts = prompts()
    frozen = data["submissions"]
    check(tuple(frozen) == NAMES, "missing comparison")
    for branch in frozen.values():
        check([x["question_sha256"] for x in branch] == list(map(fingerprint, texts)), "prompt drift")
    training = records(old)
    screen = Provenance(training)
    sources = {s for _, s, _ in training}
    controls = {family(s) for s in sources}
    check(None not in controls, "control extraction")
    suite = cases(sources)[:20]
    for i, (s, q) in enumerate(zip(windows.split(True), texts[20:], strict=True)):
        suite.append((q, q, windows.vectors(s, SEEDS["held"]), dict(group="windows", index=i)))
    cache = (
        json.loads(DETAIL.read_text(encoding="utf8")) if audit or DETAIL.exists() else dict(seal=stamp)
    )
    check(cache["seal"] == stamp, "stale verdicts")
    report = dict(
        protocol="Fixed 20 and unseen bound/output pairs. One submission per arm. No pooling.",
        arms={key: {} for key in NAMES},
        seal=stamp,
        model=data["checkpoint"],
        training=data["info"],
        attempts=1,
        complexity_checked=False,
        pyodide="0.27.7",
        architecture=data["stats"],
        changes={},
    )
    for name, start, stop, n, count in (("challenge", 0, 20, 20, 1373), ("windows", 20, 68, 48, 1728)):
        # Collapse only literally identical programs for the same question after sealing.
        chosen = {}
        for arm in NAMES:
            for i in range(start, stop):
                item = frozen[arm][i]
                chosen[(i, item["answer"])] = (item, suite[i])
        if name not in cache and not audit:
            outputs, problems = zip(*chosen.values(), strict=True)
            cache[name] = isolated(outputs, problems, screen, stamp)
            commit(DETAIL, cache)
        observed = {}
        for (i, src), result in zip(chosen, cache[name], strict=True):
            q, prompt, tests, meta = suite[i]
            check(
                result["question_sha256"] == fingerprint(prompt)
                and result["answer"] == src
                and result["total"] == len(tests)
                and result["submission"] == fingerprint(src)
                and result["origin"] == screen.check(q, prompt, src)
                and all(result[k] == v for k, v in meta.items()),
                "changed submission or origin",
            )
            observed[i, src] = result
        report["changes"][name] = len(chosen) - n
        for arm in NAMES:
            rows = [
                dict(observed[i, frozen[arm][i]["answer"]], diag=frozen[arm][i]["diag"])
                for i in range(start, stop)
            ]
            stats = summary(rows, n, count, controls)
            report["arms"][arm][name] = stats
            print(arm, name, stats, flush=True)
    check(stamp == digest(SEAL) and data["checkpoint"] == digest(MODEL), "artifact changed")
    print("report", commit(REPORT, report), flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--step", choices=["all", "fit", "seal", "judge", "audit"], default="all")
    args = p.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    old = list(known("n1_duplex"))
    if args.step in ("all", "fit"):
        if SEAL.exists():
            raise FileExistsError("already sealed; use --step judge or --step audit")
        fit(old)
    if args.step in ("all", "seal"):
        seal(old)
    if args.step in ("all", "judge", "audit"):
        judge(old, audit=args.step == "audit")


if __name__ == "__main__":
    main()

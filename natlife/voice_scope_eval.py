"""Compare held-out wording and old timing sequences without sending answers."""

import argparse
import json
from collections import Counter

import torch

from .concept_train import ROOT
from .continual import digest
from .floor_observation import audit
from .resumption_contrast_audit import check, route
from .turntaking import load_floor
from .turntaking_audit import DIALOGUES, parity
from .voice_scope_probes import PAIRS

RECOVERY = "n1_resumption_boundaries"


def assess(base, resume, verbose=False):
    results = {}
    for group, pairs in PAIRS.items():
        c = Counter()
        for left, right in pairs:
            # Identical context across arms. Query again after 16 idle updates.
            starts = ("我有点难受",)
            path = route(base, resume, starts + (left,) + (None,) * 16 + ("好了，你现在可以接着说了",))
            invited = route(base, resume, starts + (right,))
            prefix = path[0][1] == "pass" and invited[0][1] == "pass"
            hold = all(row[1] == "quiet" for row in path[1:-1])
            active = invited[-1][1] == "pass"
            resumed = path[-1][1] == "pass"
            c.update(
                pairs=1,
                prior=int(prefix),
                quiet=int(hold),
                answerable=int(active),
                continued=int(resumed),
                both=int(prefix and hold and active),
                sequence=int(prefix and hold and active and resumed),
            )
            if verbose and not (prefix and hold and active and resumed):
                print(group, left, path[1][:2], path[-1][:2], "|", right, invited[-1][:2])
        results[group] = c
    old = Counter()
    for words, targets in DIALOGUES:
        path = route(base, resume, words)
        hits = [
            (r[1] not in ("quiet", "defer")) == (target == "1")
            for r, target in zip(path, targets, strict=True)
        ]
        old.update(cases=1, consistent=int(all(hits)), turns=len(hits), correct=sum(hits))
    total = Counter()
    for v in check(base, resume).values():
        total.update(v)
    return dict(contrasts=results, legacy=old, recovery=total, perception=audit(base))


def main(name, tag, verbose=False, gpu=False):
    if not name.isidentifier() or not tag.isalnum():
        raise ValueError("invalid evaluation")
    out = ROOT / "results" / (("voice_gpu_" if gpu else "voice_scope_") + tag + ".json")
    if out.exists():
        raise FileExistsError(out)
    torch.set_num_threads(1)
    report = dict(
        name=name,
        sha256=digest(ROOT / "adapters" / (name + ".pt")),
        sources={
            f: digest(ROOT / f)
            for f in (
                "voice_scope_eval.py",
                "voice_scope_probes.py",
                "turntaking.py",
                "resumption_contrast_audit.py",
                "turntaking_audit.py",
            )
        },
    )
    if gpu:
        report["parity"] = parity(name)
    else:
        net = load_floor(name)
        resume = load_floor(RECOVERY)
        with torch.inference_mode():
            report.update(
                recovery_model=digest(ROOT / "adapters" / (RECOVERY + ".pt")),
                results=assess(net, resume, verbose),
                scope="Permission, silence and re-entry on the recurrent controller, not the quality of a generated reply. Prompts are development probes excluded from the latest adaptation only.",
            )
    with out.open("x", encoding="utf8") as file:
        json.dump(report, file, indent=2)
        file.write("\n")
    print(report.get("results", report.get("parity")), flush=True)
    if gpu and not report["parity"]["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--name", required=True)
    cli.add_argument("--tag", required=True)
    cli.add_argument("--verbose", action="store_true")
    cli.add_argument("--gpu", action="store_true")
    main(**vars(cli.parse_args()))

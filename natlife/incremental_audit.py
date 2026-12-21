"""Counterfactual probes across fresh Python processes. No web logs or chat input."""

import argparse
import json
import subprocess
import sys
import tempfile
from collections import Counter
from dataclasses import replace
from pathlib import Path
from random import Random

import torch

from .binding_eval import new_graph
from .concept_train import ROOT
from .continual import digest
from .experience_state import dump_experience, load_experience
from .growth_language import Reading
from .growth_memory import Experience, codes
from .imprint import Imprint

Q = {"use": "purpose", "trait": "property", "type": "kind"}


def isolated(path, state):
    # No episodic, trend or archive payload is carried to another day.
    rows = Experience(
        clock=state.clock, drafts=state.drafts, bindings=state.bindings, parents=state.parents
    )
    payload = dump_experience(rows)
    assert not any(payload[k] for k in ("episodes", "archive", "recent", "trends"))
    torch.save(payload, path)


def reload(path):
    return load_experience(torch.load(path, weights_only=True, map_location="cpu"))


@torch.inference_mode()
def child(folder, day):
    g = new_graph()
    g.imprint = Imprint.load()
    folder = Path(folder)
    events = json.loads((folder / f"day{day}.json").read_text(encoding="utf8"))
    result = []
    for j, row in enumerate(events):
        file = folder / f"person{j}.pt"
        m = reload(file) if file.exists() else Experience()
        act, key = row[:2]
        if day in (1, 2, 3):
            item = Reading(act, key, row[2], 0.985, 0.31)
            time = 3 * day
            turn = day * 2

            def apply(before, payload=item, override=""):
                return g.record(before, payload, time, turn, without=override, parent=turn - 1)

            now = apply(m)
            rec = dict(
                drafts=len(now.drafts),
                bindings=len(now.bindings),
                mass=round(float((now.bindings or now.drafts)[0].matrix.norm()), 6),
            )
            repeated = now
            for z in range(15):
                repeated = g.record(repeated, item, time, turn + 1 + z)
            rec.update(
                same_day=all(
                    (
                        len(repeated.drafts) == len(now.drafts),
                        len(repeated.bindings) == len(now.bindings),
                        torch.equal(
                            (repeated.drafts or repeated.bindings)[0].matrix,
                            (now.drafts or now.bindings)[0].matrix,
                        ),
                    )
                )
            )
            if day == 3:
                rec.update(
                    no_prior=not apply(m, override="draft").bindings,
                    correction=not apply(m, replace(item, value=row[3])).bindings,
                    compressed=not (now.episodic or now.archive or now.recent),
                    erase=not apply(
                        replace(m, drafts=tuple(replace(r, matrix=r.matrix * 0) for r in m.drafts))
                    ).bindings,
                    branches=all(len(r.witnesses) == 2 for r in m.drafts),
                )
            isolated(file, now)
        else:
            # A read-only trial has only a question address. Even the
            # counterfactual replacement comes from a different profile.
            def ask(state, when=10, without=""):
                return g.query(state, codes(key), Q[act], when, without)

            def swap(matrix):
                return replace(m, bindings=(replace(m.bindings[0], matrix=matrix),))

            p = ask(m)
            rec = dict(
                answer=p.value,
                origins=sorted(p.evidence.support),
                early=bool(p.settled),
                later=ask(m, 369).value,
                no_weight=ask(m, without="weight").value,
            )
            if m.bindings:
                rec["zero"] = ask(swap(m.bindings[0].matrix * 0)).value
                alternate = reload(folder / f"person{(j + 1) % len(events)}.pt")
                rec["other"] = (
                    ask(swap(alternate.bindings[0].matrix)).value if alternate.bindings else ""
                )
                edit = g.record(m, Reading(act, key, "新特征", 1.0, 0.6), 11, 8)
                rec["rollback"] = (
                    not edit.bindings and ask(edit, 11).value == "新特征" and ask(m).value == p.value
                )
        result.append(rec)
    (folder / f"observations{day}.json").write_text(
        json.dumps(result, ensure_ascii=False), encoding="utf8"
    )


def run(n=120):
    rng = Random(83127)

    def word():
        return "".join(chr(rng.randrange(0x4E00, 0x9FA6)) for _ in range(rng.randint(2, 7)))

    people = [[list(Q)[j % 3], word(), word(), word()] for j in range(n)]
    with tempfile.TemporaryDirectory(dir=ROOT / "adapters") as tmp:
        base = Path(tmp)
        logs = []
        for day in (1, 2, 3, 4):
            events = [p[: (2 if day == 4 else 4 if day == 3 else 3)] for p in people]
            input_file = base / f"day{day}.json"
            input_file.write_text(json.dumps(events, ensure_ascii=False), encoding="utf8")
            subprocess.run(
                [
                    sys.executable,
                    "-B",
                    "-m",
                    "natlife.incremental_audit",
                    "--child",
                    tmp,
                    "--day",
                    str(day),
                ],
                check=True,
            )
            input_file.unlink()
            log = base / f"observations{day}.json"
            logs.append(json.loads(log.read_text(encoding="utf8")))
            log.unlink()
            print("stage", day, len(logs[-1]), flush=True)
    totals = Counter()
    fails = []
    for j, (a, b, c, d) in enumerate(zip(*logs, strict=True)):
        controls = {
            "day_one_temporary": a["drafts"] == 1 and not a["bindings"],
            "day_two_temporary": b["drafts"] == 1 and not b["bindings"],
            "incremental": a["mass"] < b["mass"] < c["mass"],
            "duplicates_no_update": all(x["same_day"] for x in (a, b, c)),
            "promoted": not c["drafts"] and c["bindings"] == 1,
            **{k: c[k] for k in ("no_prior", "correction", "compressed", "erase", "branches")},
            "isolated_word": d["early"] and d["answer"] == people[j][2],
            "origins": d["origins"] == [1, 2, 3, 4, 5, 6],
            "long_gap": not d["later"],
            "no_weight": not d["no_weight"],
            "zero": d.get("zero") == "",
            "other": d.get("other") == people[(j + 1) % n][2],
            "revision": d.get("rollback", False),
        }
        totals.update({k: int(v) for k, v in controls.items()})
        if not all(controls.values()):
            fails.append([j, [k for k, v in controls.items() if not v]])
    summary = dict(
        scope="Synthetic concepts. Three writes in distinct Python processes and an independent read. No text parser.",
        subjects=n,
        seed=83127,
        totals=dict(totals),
        failures=fails[:10],
        first_profile=[z[0]["mass"] for z in logs[:3]],
        files={
            p: digest(ROOT / p)
            for p in (
                "incremental_audit.py",
                "imprint.py",
                "incremental.py",
                "growth_memory.py",
                "binding.py",
                "adapters/n1_incremental.pt",
            )
        },
    )
    print(totals, fails[:3], flush=True)
    (ROOT / "results/incremental_n1.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf8"
    )


if __name__ == "__main__":
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser()
    parser.add_argument("--child")
    parser.add_argument("--day", type=int)
    args = parser.parse_args()
    if args.child:
        child(args.child, args.day)
    else:
        run()

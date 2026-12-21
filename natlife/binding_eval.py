"""Check replacement of raw relations by learned weights, revisions, and sparse cue activation."""

import io
import json
from dataclasses import replace
from pathlib import Path
from random import Random

import torch

from .concept_train import ROOT
from .continual import digest
from .durability import Durability
from .experience_state import dump_experience, load_experience
from .growth_language import Reading
from .growth_memory import Experience, Growth, codes


def clone(m):
    stream = io.BytesIO()
    torch.save(dump_experience(m), stream)
    stream.seek(0)
    return load_experience(torch.load(stream, map_location="cpu", weights_only=True))


def new_graph():
    graph = Growth.load(encoder="n1_sprout_clues", branches=True)
    graph.retention = Durability.load()
    return graph


@torch.inference_mode()
def audit(n=120, seed=73612):
    torch.set_num_threads(1)
    r = Random(seed)
    graph = new_graph()

    def term():
        return "".join(chr(r.randrange(0x4E00, 0x9FA6)) for _ in range(r.randint(2, 7)))

    checks = {}
    failures = []

    def count(name, v):
        a = checks.setdefault(name, [0, 0])
        a[0] += int(bool(v))
        a[1] += 1
        if not v and len(failures) < 20:
            failures.append([i, name])

    weak = []
    high = []
    gaps = (0, 7, 14, 21, 28, 35, 60, 180, 365)
    for i in range(n):
        key, val, other = term(), term(), term()
        act, q = (("type", "kind"), ("trait", "property"), ("use", "purpose"))[i % 3]
        item = Reading(act, key, val, 1.0, 0.15)
        m = Experience()
        start = codes(key)

        def recall(state, day=14, ablation=""):
            return graph.query(state, start, q, day, without=ablation)

        for j in range(12):
            m = graph.record(m, item, 5, j + 1)
        count("same_day_no_binding", not m.bindings)
        m = graph.record(m, item, 8, 13)
        count("two_days_no_binding", not m.bindings)
        contrast = graph.record(m, replace(item, value=other), 12, 14)
        count("conflict_blocks", not contrast.bindings)
        m = graph.record(m, item, 12, 14)
        count("promoted", len(m.bindings) == 1)
        count("retired", not (m.archive or m.episodic or m.recent))
        if not m.bindings:
            continue
        only = clone(Experience(bindings=m.bindings, clock=m.clock))
        p = recall(only)
        count("novel_read_no_episodes", p.settled and p.value == val)
        count("sources", set(p.evidence.support) == {1, 13, 14})
        count("unseen_cue_empty", not graph.query(only, codes(term()), q, 14).settled)
        blank = replace(only, bindings=tuple(replace(x, matrix=x.matrix * 0) for x in only.bindings))
        count("matrix_zero_empty", not recall(blank).value)
        count("binding_erasure_empty", not recall(only, 14, "binding").value)
        shifted = replace(
            only,
            bindings=tuple(
                replace(x, matrix=graph.vector(codes(other)).reshape_as(x.matrix)) for x in only.bindings
            ),
        )
        count("substitution_changes_answer", recall(shifted).value == other)
        edit = graph.record(only, replace(item, value=other), 15, 15)
        count("retract_and_update", not edit.bindings and recall(edit, 15).value == other)
        count("branch_still_intact", recall(only, 15).value == val)
        count("long_gap_abstain", not recall(only, 377).value)
        count("long_gap_reversal", recall(only, 377, "elapsed").value == val)
        strong = Experience()
        for j, stamp in enumerate((5, 8, 12)):
            strong = graph.record(strong, replace(item, strength=0.95), stamp, j + 1)
        weak.append([int(recall(only, 12 + d).value == val) for d in gaps])
        high.append([int(recall(strong, 12 + d).value == val) for d in gaps])
        second = Experience()
        for j, stamp in enumerate((5, 8, 12)):
            second = graph.record(second, replace(item, value=other), stamp, j + 1)
        count(
            "same_query_different_history", recall(only).value == val and recall(second).value == other
        )
    m = Experience()
    k = "深岚果"
    for d in (1, 2, 3):
        m = graph.record(m, Reading("trait", k, "清香", 1.0, 0.17), d, d)
    for j in range(4, 2201):
        m = graph.record(m, Reading("located", term(), term(), 1.0, 0.17), 3, j)
    stress = {}
    for a in ("", "interference", "weight"):
        row = graph.query(m, codes(k), "property", 3, a)
        stress[a or "full"] = dict(value=row.value, sources=list(row.evidence.support))
    state = Experience()
    for j, member in enumerate(("深岚", "雨树", "细笛", "云萝", "绿堤")):
        for k in range(3):
            t = j * 4 + k + 1
            state = graph.record(state, Reading("type", member, "香草", 0.98, 0.3), j * 3 + 1 + k, t)
        if j < 4:
            state = graph.record(state, Reading("trait", member, "香甜", 0.98, 0.3), j * 3 + 3, t + 1)
    transfer = {}
    for a in ("", "weight", "binding", "experience"):
        p = graph.query(state, codes("绿堤"), "property", 15, a)
        transfer[a or "full"] = dict(
            value=p.value,
            known=p.settled,
            support=p.evidence.support,
            days=(p.trend or {}).get("dates"),
            origins=(p.trend or {}).get("turns"),
        )
    result = dict(
        n=n,
        seed=seed,
        checks=checks,
        failures=failures,
        delays=gaps,
        ordinary=torch.tensor(weak).sum(0).tolist(),
        salient=torch.tensor(high).sum(0).tolist(),
        interference_2197=stress,
        transfer=transfer,
        source=digest(Path(__file__)),
        hashes={
            k: digest(ROOT / "adapters" / (k + ".pt"))
            for k in ("n1_sprout_clues", "n1_durability", "n1_plastic", "n1_conflicts", "n1_spread")
        },
        scope="Simulated time. Structured novel concepts, not an end-to-end language score.",
    )
    print(checks, flush=True)
    print(result["ordinary"], result["salient"], stress, transfer, flush=True)
    (ROOT / "results/retention_n1.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf8"
    )
    return result


if __name__ == "__main__":
    audit()

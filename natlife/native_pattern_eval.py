"""Paired full-vocabulary generation, including explicit matrix-only transfers."""

import argparse
from collections import defaultdict
from hashlib import sha256

import torch

from .breadth_course import RESERVE_SEED
from .native_pattern_runtime import Pattern, load
from .native_trace_fit import REPORT, ROOT, STORE, digest, fingerprint, write_report
from .twin_probe import strict
from .visit_course import UNCERTAIN
from .visit_eval import suite


def score(rows):
    cells = [a for row in rows for a in row["arms"]]
    ok = lambda v, g: strict(v) == strict(g)
    return dict(
        pairs=len(rows),
        both=sum(all(ok(a["full"], a["expected"]) for a in row["arms"]) for row in rows),
        changed=sum(len({strict(a["full"]) for a in row["arms"]}) > 1 for row in rows),
        total=len(cells),
        correct=sum(ok(a["full"], a["expected"]) for a in cells),
        literal=sum(a["full"] == a["expected"] for a in cells),
        short=sum(ok(a["immediate"], a["expected"]) for a in cells),
        nothing=sum(ok(a["full"], UNCERTAIN) for a in cells),
        active=sum(a["active"] for a in cells),
        after24=sum(ok(a["after24"], a["expected"]) for a in cells),
        after180_empty=sum(ok(a["after180"], UNCERTAIN) for a in cells),
        first_empty=sum(ok(a["single"], UNCERTAIN) for a in cells),
        blank_empty=sum(ok(r["blank"], UNCERTAIN) for r in rows),
        restored=sum(a["immediate"] == a["full"] for a in cells),
        reset=sum(r["cleared"] == r["blank"] for r in rows),
    )


def clean(rt):
    m = rt.memory
    return torch.equal(m.live_W1, m.W1_init) and torch.equal(m.live_W2, m.W2_init)


def evaluate(rt, episodes, out, context):
    groups = defaultdict(list)
    data = []
    for idx, (style, pair) in enumerate(episodes):
        rt.reset()
        q = pair[0].question
        if q != pair[1].question or pair[0].events[-1] != pair[1].events[-1]:
            raise RuntimeError("not matched")
        blank = rt.generate(q)["text"]
        arms = []
        for t in pair:
            rt.reset()
            first = [rt.write(t.events[0])]
            single = rt.generate(q)["text"]
            # Restart before the full experience to keep the control separate.
            rt.reset()
            writes = [rt.write(x) for x in t.events]
            saved = rt.snapshot()
            immediate = rt.generate(q)["text"]
            rt.reset()
            if not clean(rt):
                raise RuntimeError("matrix residue after reset")
            replay = Pattern(rt.fw, rt.net, rt.gate)
            replay.restore(saved)
            full = replay.generate(q)
            if full["text"] != immediate:
                raise RuntimeError("matrix roundtrip mismatch")
            replay.advance(24)
            delay = replay.generate(q)["text"]
            replay.advance(156)
            if not clean(replay):
                raise RuntimeError("residual after 180 simulated days")
            late = replay.generate(q)["text"]
            arms.append(
                dict(
                    full=full["text"],
                    active=full["active"],
                    immediate=immediate,
                    first=first,
                    single=single,
                    writes=writes,
                    after24=delay,
                    after180=late,
                )
            )
        rt.reset()
        cleared = rt.generate(q)["text"]
        if cleared != blank:
            raise RuntimeError("blank changed")
        for a, t in zip(arms, pair, strict=True):
            a.update(events=t.events, expected=t.answer)
        mode, topic = pair[0].category.split("_", 1)
        row = dict(
            style=style, mode=mode, topic=topic, question=q, arms=arms, blank=blank, cleared=cleared
        )
        for k in (style, mode, topic):
            groups[k].append(row)
        data.append(row)
        if (idx + 1) % 5 == 0:
            print(idx + 1, "/", len(episodes), score(data)["correct"], flush=True)
    write_report(out, dict(**context, rows=data))
    return dict(
        overall=score(data), groups={k: score(v) for k, v in groups.items()}, details=digest(out)
    )


@torch.no_grad()
def run(name, tag, reader, gate, threads):
    if not tag.isalnum():
        raise ValueError("invalid evaluation tag")
    out = REPORT / f"pattern_eval_{tag}.json"
    local = STORE / f"pattern_eval_{tag}.details.json"
    if out.exists() or local.exists():
        raise FileExistsError(tag)
    episodes = suite(RESERVE_SEED, 2)
    rt, info, ledger = load(name, reader, gate, threads)
    fingerprints = {
        fingerprint(s) for _, twins in episodes for t in twins for s in (*t.events, t.question)
    }
    if fingerprints & ledger:
        raise ValueError("training/test input overlap")
    meta = dict(
        name=name,
        reader=reader,
        gate=gate,
        weights=info,
        seed=RESERVE_SEED,
        unique=len(fingerprints),
        inputs=sha256("".join(sorted(fingerprints)).encode()).hexdigest(),
        sources={
            f: digest(ROOT / f)
            for f in (
                "native_pattern_eval.py",
                "native_pattern_runtime.py",
                "native_pattern.py",
                "native_phase.py",
                "native_plastic.py",
                "native_trace.py",
                "native_trace_runtime.py",
                "visit_course.py",
                "visit_eval.py",
                "twin_probe.py",
            )
        },
    )
    print("ready", name, reader, gate, flush=True)
    results = evaluate(rt, episodes, local, meta)
    write_report(
        out,
        dict(
            **meta,
            **results,
            scope="Synthetic five-domain development probes with fixed history pairs. Raw prompts are not passed to the decoder except the current question. The optional sparse path uses a learned uncertainty embedding. Date stamps and elapsed time are simulated separately. Results do not imply general chat or long-term autobiographical memory.",
        ),
    )
    print("done", results["overall"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for k in ("name", "reader", "gate", "tag"):
        parser.add_argument("--" + k, required=True)
    parser.add_argument("--threads", type=int, default=2)
    run(**vars(parser.parse_args()))

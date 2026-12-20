"""Fail on absent suites, changed files, or failed Galaxy acceptance criteria."""

from pathlib import Path
import argparse
import json
from .continual import digest
from .experience import improved, normalize
from .field_eval import CHECKS, PAIRS
import re
from .real_model_eval import CASES
from .persona_eval import PROBES, evaluate_probe
from .transfer_eval import NEW, DIALOGUE, score

RESULTS = Path(__file__).parent / "results"


def read(name):
    return json.loads((RESULTS / (name + ".json")).read_text(encoding="utf8"))


def verify(name):
    release = read("release_" + name)
    checks = {}
    for lane, meta in release["adapters"].items():
        path = Path(meta["path"])
        training = read("train_" + path.stem)
        checks[lane + "_weights"] = (
            digest(path) == meta["sha256"] == training["sha256"]
            and training["with_gradient"] > 9529600
            and training["data_sha256"] == digest(training["data"])
        )
        stage = training
        seen = {path.stem}
        while stage["parent"]:
            prev = Path(stage["parent"])
            if prev.stem in seen:
                raise ValueError("cyclic adapter ancestry")
            seen.add(prev.stem)
            parent = read("train_" + prev.stem)
            checks[lane + "_weights"] &= (
                digest(prev) == stage["parent_sha256"] == parent["sha256"]
                and digest(parent["data"]) == parent["data_sha256"]
                and parent["rank"] <= stage["rank"]
            )
            stage = parent
        gpu = read("gpu_" + path.stem)
        checks[lane + "_gpu"] = (
            gpu["sha256"] == meta["sha256"]
            and gpu["passed"]
            and len(gpu["cases"]) >= 3
            and gpu["parameter_device"].startswith("privateuseone")
            and all(
                c["same_tokens"] and c["gpu"] and c["cpu"] == c["gpu"] and c["max_logit_error"] < 0.01
                for c in gpu["cases"]
            )
        )
    for scene, distances in [("star", [0, 4, 8, 16, 24]), ("cloud", [0, 8, 16, 24, 32, 48])]:
        context = read("context_" + scene + "_" + Path(release["adapters"]["context"]["path"]).stem)
        curve = context["forgetting"]["strategies"]["patch_memory"]
        queries = [
            context[k]["strategies"]["patch_memory"]["queries"] for k in ("continuation", "concept")
        ]
        checks[scene] = (
            context["sha256"] == release["adapters"]["context"]["sha256"]
            and context["audit"]["slow_state_unchanged"]
            and [len(q) for q in queries] == [4, 5]
            and all(
                q["passed"] and q["response"] and not q.get("stale_value_present")
                for group in queries
                for q in group
            )
            and set(map(int, curve)) == set(distances)
            and all(m["fact_recall"] >= 0.75 and len(m["hits"]) == 4 for m in curve.values())
        )
    persona = release["persona"]["cases"]
    marks = [evaluate_probe(r["response"], p) for r, p in zip(persona, PROBES, strict=True)]
    checks["persona"] = (
        len(marks) == 25
        and sum(m["passed"] for m in marks) >= 23
        and all(not m["self_ai_mention"] for m in marks)
        and all(m["passed"] for m in marks if m["kind"] == "identity")
        and "Galaxy" in marks[0]["response"]
    )
    real = release["real"]["cases"]
    hits = [
        p["category"]
        for r, p in zip(real, CASES, strict=True)
        if r["messages"][-1]["content"] == p["prompt"] and any(k in r["response"] for k in p["any"])
    ]
    checks["real"] = len(real) == 26 and len(hits) >= 22 and set(hits) == {c["category"] for c in CASES}
    checks["honesty_clarification_verification"] = all(
        hits.count(kind) == 2 for kind in ("honesty", "clarify", "verify")
    )
    for suite, bank, minimum in (("dialogue", DIALOGUE, 7), ("transfer", NEW, 24)):
        hits = [
            spec[0]
            for r, spec in zip(release[suite]["cases"], bank, strict=True)
            if r["messages"][-1]["content"] == spec[-3] and score(r["response"], *spec[-2:])
        ]
        checks[suite] = len(hits) >= minimum and set(hits) == {c[0] for c in bank}
        if suite == "transfer":
            checks["honesty_clarification_verification"] &= all(
                hits.count(kind) == 4 for kind in ("honesty", "clarify", "verify")
            )
    checks["immutable"] = bool(release["audits"]) and all(
        a["slow_state_unchanged"] and a["live_memory_unchanged"] for a in release["audits"].values()
    )
    async_result = read("async_galaxy24")
    checks["scheduler"] = (
        async_result["passed"]
        and len(async_result["cases"]) == 5
        and async_result["sha256"] == release["adapters"]["context"]["sha256"]
    )
    skills = release["adapters"]["skills"]
    branch = Path(skills["path"]).stem
    field = read("field_" + branch)
    hits = [
        kind
        for r, (kind, q, pattern) in zip(field["cases"], CHECKS, strict=True)
        if r["query"] == q and re.search(pattern, re.sub(r"\s+", "", r["response"]))
    ]
    checks["field"] = (
        field["sha256"] == skills["sha256"]
        and field["audit"]["slow_state_unchanged"]
        and field["audit"]["live_memory_unchanged"]
        and len(hits) >= 15
        and set(hits) == {c[0] for c in CHECKS}
    )

    def pair_count(data):
        matched = [
            r["query"] == q and bool(re.search(pattern, re.sub(r"\s+", "", r["response"])))
            for r, (_, q, pattern) in zip(data["cases"], PAIRS, strict=True)
        ]
        return sum(matched), sum(a and b for a, b in zip(matched[::2], matched[1::2], strict=True))

    old = read("pairs_v0.1")
    new = read("pairs_" + branch)
    old_score = pair_count(old)
    new_score = pair_count(new)
    checks["paired_gain"] = (
        new["sha256"] == skills["sha256"]
        and digest(old["adapter"]) == old["sha256"]
        and all(
            t["audit"]["slow_state_unchanged"] and t["audit"]["live_memory_unchanged"]
            for t in [old, new]
        )
        and all(x > y for x, y in zip(new_score, old_score))
    )
    exp = read("experience_" + branch)
    trial = exp["trial"]
    unseen = exp["unseen_after"]
    heldout = trial["heldout"]
    observed = {c["query"] for c in exp["training_observations"] + exp["canary"]}
    checks["idle"] = (
        async_result["unique_ideas"] >= 2
        and async_result["idle_actions"] == 0
        and {"review", "imagine"}.issubset(async_result["idle_topics"])
        and async_result["planner_audit"]["slow_state_unchanged"]
        and all(t["slow_state_unchanged"] for t in async_result["actor_audits"].values())
        and bool(async_result["actor_adapters"])
        and set(async_result["actor_adapters"].values()).issubset(
            {m["sha256"] for m in release["adapters"].values()}
        )
    )
    checks["concurrency"] = (
        any(c["overlap_sec"] > 0 for c in async_result["cases"])
        and async_result["on_failure"] == "think"
        and async_result["on_success"] == "act"
    )

    checks["experience"] = (
        exp["passed"]
        and exp["history"] == ["canary", "promote"]
        and trial["metrics"]["parent_sha256"] == skills["sha256"]
        and trial["metrics"]["data_sha256"] == digest(trial["metrics"]["data"])
        and improved(trial["before"], trial["after"], heldout)
        and len({r["query"] for r in exp["canary"]}) == 4
        and len({r["query"] for r in unseen}) == 8
        and not observed.intersection(r["query"] for r in unseen)
        and all(
            x["query"] == y["query"] and x["target"] == y["target"]
            for x, y in zip(exp["unseen_before"], unseen, strict=True)
        )
        and sum(normalize(x["target"]) == normalize(x["response"]) for x in unseen) == exp["after"] >= 6
        and exp["after"] > exp["before"]
        and exp["trial"]["metrics"]["rank"] > exp["trial"]["parent_rank"]
        and digest(exp["reloaded"]) == exp["trial"]["metrics"]["sha256"]
    )
    if "roles" in release["adapters"]:
        role = release["adapters"]["roles"]
        for suite in ("names", "profile"):
            data = read(suite + "_" + Path(role["path"]).stem)
            cases = data["cases"]
            passed = [
                bool(re.search(r.get("expected") or r["pattern"], r["response"], re.I))
                and "galaxy" not in r["response"].lower()
                and "清和" not in r["response"]
                for r in cases
            ]
            checks[suite] = (
                data["sha256"] == role["sha256"]
                and data["audit"]["slow_state_unchanged"]
                and data["audit"]["live_memory_unchanged"]
                and len(cases) == 24
                and (
                    all(passed)
                    if suite == "names"
                    else sum(passed) >= 22
                    and sum(hit and c["kind"] == "recall" for hit, c in zip(passed, cases)) == 12
                )
            )
    return checks


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("name")
    checks = verify(p.parse_args().name)
    print(checks)
    raise SystemExit(int(not all(checks.values())))

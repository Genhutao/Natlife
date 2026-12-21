"""N1 Python generation. Train only on authored practice, never import challenge definitions."""

import argparse
import hashlib
import json
import random
import time
from collections import defaultdict

import torch

from .concept_train import ROOT
from .continual import digest
from .program_curriculum import samples
from .program_model import BOS, EOS, ProgramN1, lex, vocabulary
from .timeline import batch_text


def rows():
    for q, p, _ in samples():
        yield q, p
    for f in ("algorithm_contrasts", "algorithm", "python_practice"):
        for line in (ROOT / "data" / (f + ".jsonl")).read_text(encoding="utf8").splitlines():
            ex = json.loads(line)
            yield ex["messages"][-1]["content"], ex["target"]


def split():
    """Withhold one phrasing of each program. This measures interpolation, not unseen algorithms."""
    by_program = defaultdict(list)
    unique = {}
    for q, p in rows():
        if q in unique:
            if unique[q] != p:
                raise ValueError("ambiguous training variant")
            continue
        unique[q] = p
        by_program[p].append(q)
    train = []
    validation = []
    for p, qs in by_program.items():
        if len(qs) > 1:
            validation.append((qs[-1], p))
            qs = qs[:-1]
        train.extend((q, p) for q in qs)
    return train, validation


def lesson_modules(breadth=False, algorithms=False):
    from . import sequence_curriculum, window_curriculum

    modules = (sequence_curriculum, window_curriculum)
    if breadth:
        from . import graph_lessons, structured_lessons

        modules += (graph_lessons, structured_lessons)
    if algorithms:
        from . import algorithm_lessons

        modules += (algorithm_lessons,)
    return modules


def compositional_rows(breadth=False, algorithms=False):
    for mod in lesson_modules(breadth, algorithms):
        for q, p, family in mod.samples():
            yield q, p, family


def train(
    steps=3600,
    bs=12,
    seed=38143,
    grounded=False,
    resume=False,
    compose=False,
    breadth=False,
    algorithms=False,
    planning=False,
):
    torch.set_num_threads(4)
    torch.manual_seed(seed)
    rng = random.Random(seed)
    if planning:
        algorithms = True
        from . import contest_practice
        from .algorithm_verify import corpus
        from .plan_program import PlanningProgram, blueprint, paraphrase

        programs, count, stream = corpus(contest_practice)
        audit = json.loads((ROOT / "results" / "contest_corpus.json").read_text(encoding="utf8"))
        if (
            not programs
            or count != audit["totals"]["questions"]
            or audit["stream_sha256"] != stream
            or audit["failures"]
            or len(programs) != audit["totals"]["accepted"]
        ):
            raise ValueError("unverified practice programs")
    if algorithms:
        from .algorithm_lessons import samples as algorithm_samples

        audit = json.loads((ROOT / "results" / "algorithm_corpus.json").read_text(encoding="utf8"))
        check = hashlib.sha256()
        programs = set()
        for instruction, source, category in algorithm_samples():
            check.update(json.dumps([instruction, source, category], ensure_ascii=False).encode())
            programs.add(source)
        if (
            audit["stream_sha256"] != check.hexdigest()
            or audit["failures"]
            or audit["totals"]["accepted"] != len(programs)
            or not programs
        ):
            raise ValueError("algorithm curriculum changed or failed verification")
        breadth = True
    compose = compose or breadth
    data, val = split()
    families = {}
    if compose:
        grounded = True
        for q, p, family in compositional_rows(breadth, algorithms):
            data.append((q, p))
            families[p] = family
    if planning:
        for q, p, family in contest_practice.samples():
            data.append((q, p))
            families[p] = family
        if len(set(q for q, p in data)) != len(data):
            raise ValueError("duplicate instruction")
    words = vocabulary(p for q, p in data)
    lookup = {w: i for i, w in enumerate(words)}
    if compose:
        from .compositional_code import load_contextual, warm_start
        from .program_model import load_program

        parent = (
            ROOT
            / "adapters"
            / ("n1_breadth.pt" if algorithms else "n1_composition.pt" if breadth else "n1_grounded.pt")
        )
        if planning:
            parent = ROOT / "adapters" / "n1_algorithms.pt"
            model = warm_start(load_contextual(parent), words, PlanningProgram)
            plans = {p: blueprint(p, words) for p in sorted(set(p for q, p in data))}
        else:
            model = warm_start((load_contextual if breadth else load_program)(parent), words)
    else:
        model = ProgramN1(words)
    sequences = [[BOS, *[lookup[w] for w in lex(p)], EOS] for q, p in data]
    sorted_ids = sorted(range(len(data)), key=lambda j: len(sequences[j]))
    name = "n1_grounded" if grounded else "n1_program"
    if compose:
        name = "n1_composition"
    if breadth:
        name = "n1_algorithms" if algorithms else "n1_breadth"
    if planning:
        name = "n1_planning"
    path = ROOT / "adapters" / (name + ".pt")
    groups = {p: i for i, p in enumerate(sorted({p for _, p in data}))}
    if compose:
        names = sorted({families.get(p, p) for p in groups})
        groups = {p: names.index(families.get(p, p)) for p in groups}
    objective = (
        torch.nn.Linear(model.writer.hidden_size, len(set(groups.values()))) if grounded else None
    )
    params = list(model.parameters())
    if objective is not None:
        params += list(objective.parameters())
    opt = torch.optim.AdamW(
        params,
        lr=0.00046
        if planning
        else 0.00061
        if algorithms
        else 0.00072
        if breadth
        else 0.00092
        if compose
        else 0.0012
        if grounded
        else 0.002,
        weight_decay=0.01,
    )
    lr = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, 0.00018)
    report = dict(
        grounded=grounded,
        seed=seed,
        batch=bs,
        steps=steps,
        train=len(data),
        withheld=len(val),
        programs=len(set(p for q, p in data)),
        sha256_train=hashlib.sha256(json.dumps(data, ensure_ascii=False).encode()).hexdigest(),
        parameters=sum(p.numel() for p in model.parameters()),
        trainable=sum(p.numel() for p in model.parameters() if p.requires_grad),
        vocabulary=len(words),
        longest=max(map(len, sequences)),
        log=[],
    )
    if compose:
        report.update(parent_sha256=digest(parent), families=sorted(set(families.values())))
    print(report, flush=True)
    batches = []
    start = time.perf_counter()
    hits = 0
    last = 0
    first = 1
    snapshot = path.with_suffix(".resume")
    if resume:
        saved = torch.load(snapshot, map_location="cpu", weights_only=True)
        history = saved["report"]
        if any(history.get(k) != v for k, v in report.items() if k != "log"):
            raise ValueError("different data, model or training schedule")
        model.load_state_dict(saved["model"])
        if objective is not None:
            objective.load_state_dict(saved["objective"])
        opt.load_state_dict(saved["optimizer"])
        lr.load_state_dict(saved["schedule"])
        torch.set_rng_state(saved["random"])
        rng.setstate(saved["sampling"])
        batches = saved["batches"]
        report = history
        start -= report["log"][-1]["elapsed"]
        first = report["log"][-1]["step"] + 1
    for step in range(first, steps + 1):
        if not batches:
            work = sorted_ids
            if planning:
                work = (
                    work
                    + [i for i in sorted_ids if families.get(data[i][1], "").startswith("contest_")] * 3
                )
            ids = sorted(work, key=lambda j: len(sequences[j]) + rng.uniform(-22, 22))
            batches = [ids[i : i + bs] for i in range(0, len(ids), bs)]
            rng.shuffle(batches)
        indices = batches.pop()
        prompts = [data[j][0] for j in indices]
        if compose:
            prompts = [
                rng.choice(
                    (
                        "",
                        "",
                        "请用 Python 3 实现函数 solve，按题目变量顺序传参，只输出完整代码。",
                        "用Python写成solve。",
                    )
                )
                + q
                for q in prompts
            ]
        if planning:
            prompts = [paraphrase(q, rng) for q in prompts]
        q, l = batch_text(prompts)
        # Vary individual input characters. Targets and their boundaries stay complete.
        q.masked_fill_((q >= 8) & (torch.rand(q.shape) < (0.018 if compose else 0.075)), 3)
        width = max(len(sequences[j]) for j in indices)
        y = torch.tensor([sequences[j] + [0] * (width - len(sequences[j])) for j in indices])
        opt.zero_grad(set_to_none=True)
        supervision = (
            (objective, torch.tensor([groups[data[j][1]] for j in indices])) if grounded else None
        )
        if planning:
            supervision = (*supervision, torch.tensor([plans[data[j][1]] for j in indices]))
        loss, exact = model.loss(q, l, y, supervision)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
        opt.step()
        lr.step()
        hits += int(exact)
        last += len(indices)
        if step == 1 or step % 100 == 0 or step == steps:
            row = dict(
                step=step,
                loss=round(float(loss.detach()), 4),
                teacher_forced=round(hits / last, 4),
                elapsed=round(time.perf_counter() - start, 1),
            )
            print(row, flush=True)
            report["log"].append(row)
            hits = last = 0
        if step % 300 == 0 or step == steps:
            tmp = path.with_suffix(".saving")
            torch.save(
                dict(
                    report=report,
                    model=model.state_dict(),
                    optimizer=opt.state_dict(),
                    schedule=lr.state_dict(),
                    objective=objective.state_dict() if objective is not None else None,
                    random=torch.get_rng_state(),
                    sampling=rng.getstate(),
                    batches=batches,
                ),
                tmp,
            )
            tmp.replace(snapshot)
    tmp = path.with_suffix(".pending")
    torch.save(model.checkpoint(), tmp)
    tmp.replace(path)
    report["sha256"] = digest(path)
    model.eval()
    for subset, examples in [("validation", val), ("training", data[::4])]:
        match = ended = 0
        for i in range(0, len(examples), 16):
            chunk = examples[i : i + 16]
            results = model.generate([q for q, p in chunk])
            for (_, p), (s, done) in zip(chunk, results, strict=True):
                match += int(done and s == p)
                ended += int(done)
        report[subset] = dict(count=len(examples), reproduced=match, eos=ended)
        print(subset, report[subset], flush=True)
    (ROOT / "results" / f"train_{name}.json").write_text(json.dumps(report, indent=2), encoding="utf8")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=3600)
    ap.add_argument("--grounded", action="store_true")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--compose", action="store_true")
    ap.add_argument("--breadth", action="store_true")
    ap.add_argument("--algorithms", action="store_true")
    ap.add_argument("--planning", action="store_true")
    train(**vars(ap.parse_args()))

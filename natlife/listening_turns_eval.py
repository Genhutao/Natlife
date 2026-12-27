"""Independent cue contrasts, including questions which do not change an event."""

import argparse
import json
from collections import Counter
from hashlib import sha256

import torch

from .concept_train import ROOT
from .continual import digest
from .listening_course import norm
from .listening_edits import NAME, load
from .listening_edits_data import blocks as inherited
from .listening_edits_eval import probes, repair_score
from .listening_edits_fit import record
from .listening_eval import cases, natural, score
from .listening_joint_eval import timing
from .listening_turns_fit import BASE, blocks, read, sources

ASK = (
    ("他最后来没来呀？", "stood_up", "showed_up"),
    ("等到的人有出现吗？", "showed_up", "stood_up"),
    ("我有没有取得那个名额？", "won", "lost"),
    ("结果是落选了还是入围了？", "lost", "won"),
    ("当初提的稿最终用上了没有啊", "used", "replaced"),
    ("我的成果是被承认了么？", "credited", "stolen"),
    ("我刚说他们喊上我没？", "invited", "alone"),
    ("他到底是信我还是没信呀？", "believed", "blamed"),
    ("最后那版他们留没留下？", "used", "replaced"),
    ("我说的是她有来见我吗？", "showed_up", "stood_up"),
    ("那按我说的，我考中了没？", "won", "lost"),
    ("嗯，所以弄到最后我过关了吗", "lost", "won"),
)
KEEP = (
    "照我说的原话读一遍，‘更正下他没来’。",
    "别人说自己弄反了，你会怎么劝他？",
    "刚刚我的意思你听得挺准的。",
    "这段是真事，我没有夸张。",
    "她那句‘事情其实反过来’可以帮我改一下吗？",
    "以后要是说错了能不能改？",
    "下回万一讲反了呢？",
    "我的经历没有编造。",
)


def questions(model):
    rows = []
    for text, a, b in ASK:
        rows.append(("confirmation", text, a, b, "recap"))
    for text in KEEP:
        rows.append(("retain", text, "lost", "won", "pass"))
    measures = {}
    for which, text, a, b, gold in rows:
        stats = measures.setdefault(which, Counter())
        moves = model.reader.edits([text, text], [a, b])
        predicted = [e.move if e.strength >= 0.85 else "pass" for e in moves]
        stats.update(
            total=2,
            correct=predicted.count(gold),
            pairs=1,
            both=int(predicted == [gold, gold]),
            false_change=sum(x in ("correct", "cancel") for x in predicted),
        )
    return measures


def audit(meta, stream, samples, reserved, queries):
    h = sha256()
    batches = stream(meta["seed"], meta["width"], samples, reserved)
    seen = set()
    for _ in range(meta["steps"]):
        rows = next(batches)
        record(h, rows)
        seen.update(norm(x.text) for x, *_ in rows)
    if h.hexdigest() != meta["row_sha256"] or seen & reserved:
        raise ValueError("changed material or fold collision")
    return dict(
        history=h.hexdigest(),
        protected=len(seen & reserved),
        overlap={k: len(seen & v) for k, v in queries.items()},
    )


def evaluate(tag, sealed):
    if not tag.isalnum():
        raise ValueError("bad name")
    name = NAME + tag
    meta = json.loads((ROOT / "results" / ("train_" + name + ".json")).read_text("utf8"))
    base, samples, protected = read()
    if not (
        meta["sources"] == sources()
        and meta["parent_sha256"] == base["sha256"]
        and meta["sha256"] == digest(ROOT / "adapters" / (name + ".pt"))
        and meta["teacher"] == base["teacher"]
    ):
        raise ValueError("changed model")
    model = load(name)
    target = {norm(t) for t, *_ in ASK} | {norm(t) for t in KEEP}
    surface = set()
    observed = score(model, list(cases()), surface)
    queries = dict(
        additional=target, original={norm(r[0]) for _, pair in probes() for r in pair}, events=surface
    )
    summary = dict(
        sha256=meta["sha256"],
        parent=base["sha256"],
        evaluator=digest(ROOT / "listening_turns_eval.py"),
        probes=digest(ROOT / "listening_edits_eval.py"),
        sealed=sealed,
        parent_audit=audit(base, inherited, samples, protected, queries),
        run_audit=audit(meta, blocks, samples, protected, queries),
        additional={k: questions(m) for k, m in ((BASE, load(BASE)), (name, model))},
        repair=repair_score(model.reader),
        groups=observed["groups"],
        natural=natural(model, meta["teacher"], 0 if sealed else 1),
        timing=timing(model, meta["teacher"], 0 if sealed else 1),
        scope="Two controlled prior outcomes for every new question. Same-provider paired event development includes both arms. Does not test full dispatch, emotional realism or free answers. Overlap audited for two latest stages.",
    )
    with (ROOT / "results" / (name + ("_test" if sealed else "_dev") + ".json")).open(
        "x", encoding="utf8"
    ) as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
        f.write("\n")
    for k, v in summary["additional"].items():
        print(k, dict(v), flush=True)
    print(
        "repairs",
        {k: (v["correct"], v["total"]) for k, v in summary["repair"]["categories"].items()},
        flush=True,
    )
    print("events", {k: (v["passed"], v["total"]) for k, v in summary["groups"].items()}, flush=True)
    print(summary["natural"], summary["run_audit"]["overlap"], flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("tag")
    cli.add_argument("--sealed", action="store_true")
    torch.set_num_threads(1)
    evaluate(**vars(cli.parse_args()))

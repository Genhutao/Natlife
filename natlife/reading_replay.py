"""Generate on a fixed independent reading split, without teacher answers.

Each scene has one uninterrupted conversation in each arm. The control arm
gets all user questions and none of the passage. Withholding a passage does
not create a gold label of ignorance. We only count chance matches there.
"""

import argparse
import gc
import json
import random
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

from .concept_train import ROOT
from .continual import digest
from .reading_train import UNKNOWN
from .studio_collect import HOME
from .twin_probe import strict


def load(path):
    return [json.loads(x) for x in path.read_text(encoding="utf8").splitlines() if x.strip()]


def norm(text):
    return "".join(c for c in unicodedata.normalize("NFKC", text.lower()) if c.isalnum())


def keys(row):
    fields = [norm(m["content"]) for m in row["messages"]]
    return fields[0], "".join(fields)


def check_split(holdout, prior):
    reserved = [keys(row) for row in holdout]
    scenes = {x["meta"].get("scene") for x in holdout}
    scenes.discard(None)
    common = Counter(first=0, prompt=0, scene=0)
    first = set()
    full = set()
    groups = set()
    for x in prior:
        a, b = keys(x)
        first.add(a)
        full.add(b)
        groups.add(x["meta"].get("scene"))
    for f, q in reserved:
        common["first"] += f in first
        common["prompt"] += q in full
    common["scene"] = len(scenes & groups)
    if any(common.values()):
        raise ValueError(("overlap", common))
    return dict(common)


def group(records):
    by = defaultdict(list)
    for x in records:
        by[x["messages"][0]["content"]].append(x)
    for first, rows in by.items():
        rows.sort(key=lambda x: len(x["messages"]))
        if "\n" not in first:
            raise ValueError("missing passage boundary")
        history = []
        for row in rows:
            messages = row["messages"]
            if messages[:-1] != history or messages[-1]["role"] != "user":
                raise ValueError("inconsistent prefix")
            history = messages + [dict(role="assistant", content=row["target"])]
        yield rows


def inputs(rows, answer, cut=False):
    live = [[] for _ in rows]
    for j in range(max(map(len, rows))):
        active = [i for i, block in enumerate(rows) if j < len(block)]
        for i in active:
            msg = rows[i][j]["messages"][-1]
            if cut and j == 0:
                msg = dict(role="user", content=msg["content"].rsplit("\n", 1)[1])
            live[i].append(msg)
        replies = answer([list(live[i]) for i in active])
        for i, val in zip(active, replies, strict=True):
            live[i].append(dict(role="assistant", content=val))
    return [[m["content"] for m in hist[1::2]] for hist in live]


def summary(records):
    tally = Counter()
    for row in records:
        q = row["meta"]
        tally["n"] += 1
        tally["multi_evidence"] += bool(q.get("multi"))
        tally["unknown"] += bool(q.get("unknown"))
        tally["target_verbatim_in_first_user"] += row["target"] in row["messages"][0]["content"]
    return dict(tally)


def grade(row, full, cut):
    gold = strict(row["target"])
    has_text = not row["meta"].get("unknown", False)
    scores = Counter(total=1, match=int(strict(full) == gold), control_match=int(strict(cut) == gold))
    scores["invariant"] += int(strict(full) == strict(cut))
    if has_text:
        scores["full_only"] += int(strict(full) == gold and strict(cut) != gold)
        scores["copied_from_passage"] += int(
            bool(strict(full)) and strict(full) in row["messages"][0]["content"].rsplit("\n", 1)[0]
        )
    else:
        allowed = {strict(t) for t in UNKNOWN}
        scores["any_known_abstention"] = int(strict(full) in allowed)
        scores["control_abstention"] = int(strict(cut) in allowed)
    return scores


def evaluate(blocks, answer, write, batch=32):
    groups = defaultdict(Counter)
    for start in range(0, len(blocks), batch):
        subset = blocks[start : start + batch]
        replies = inputs(subset, answer)
        cut = inputs(subset, answer, True)
        for i, rows in enumerate(subset):
            complete = True
            all_answerable = True
            for j, row in enumerate(rows):
                meta = row["meta"]
                values = grade(row, replies[i][j], cut[i][j])
                names = ["all", "source_" + meta["source"], "family_" + meta["family"]]
                if meta.get("unknown"):
                    all_answerable = False
                    names.append("unknown")
                else:
                    names.extend(("answerable", "followup" if j else "first"))
                    if meta.get("multi"):
                        names.append("multi_evidence")
                for k in names:
                    groups[k].update(values)
                complete &= bool(values["match"])
            groups["dialogues"].update(
                total=1,
                exact=int(complete),
                answerable=int(all_answerable),
                answerable_exact=int(complete and all_answerable),
            )
            write(dict(group=start + i, full=replies[i], cut=cut[i]))
        print(start + len(subset), dict(groups["answerable"]), flush=True)
    return dict(groups)


def run(name, split="studio160"):
    from .batch_decode import chat_many, client_for

    if not name.isalnum() or not split.isalnum():
        raise ValueError("unsupported path")
    ck = ROOT / "adapters" / (name + ".pt")
    key = "reading_replay_" + name + "_" + split
    path = ROOT / "results" / (key + ".json")
    log = ROOT / "adapters" / (key + ".jsonl")
    if path.exists() or log.exists():
        raise FileExistsError(key)
    data = HOME / (split + ".holdout.jsonl")
    ref = load(data)
    check = json.loads((ROOT / "results" / ("train_" + split + ".json")).read_text(encoding="utf8"))
    if digest(data) != check["holdout"]["sha256"]:
        raise ValueError("holdout changed")
    student = digest(ck)
    panels = list(group(ref))
    shuffled = ref.copy()
    random.Random(20261221).shuffle(shuffled)
    overlap = {}
    for trial in dict.fromkeys(
        ("studio64", "studio80", "studio96", "studio112", "studio128", "studio144", split, name)
    ):
        train = HOME / (trial + ".train.jsonl")
        if not train.exists():
            raise FileNotFoundError(train)
        overlap[trial] = dict(data=digest(train), **check_split(ref, load(train)))
    gc.collect()
    client = client_for(str(ck), threads=2)

    def respond(rows):
        return chat_many(client, rows, limit=24, batch_size=8)

    with log.open("x", encoding="utf8") as handle:

        def record(row):
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            handle.flush()

        groups = evaluate(panels, respond, record)
    if digest(ck) != student:
        raise ValueError("student changed during replay")
    info = dict(
        model=name,
        sha256=student,
        split=split,
        data=digest(data),
        source=digest(Path(__file__)),
        log=digest(log),
        overlap=overlap,
        prior_nll_slice=summary(shuffled[:120]),
        composition=summary(ref),
        scores=groups,
        scope="All original held-out scenes with the student's previous completions. Exact short strings only. Control removes the passage. Unknown has a separate finite paraphrase count. Absence of normalized input matches is not proof of unseen grammar.",
    )
    path.write_text(json.dumps(info, indent=2) + "\n", encoding="utf8")
    print(groups["answerable"], groups["unknown"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--name", required=True)
    p.add_argument("--split", default="studio160")
    run(**vars(p.parse_args()))

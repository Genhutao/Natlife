"""Closed-loop evaluation on the full paired partition used by choice_train.

The student is never shown a reference reply. Stable-answer questions and
interventions where the last user message is identical are reported separately.
"""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from .choice_train import PARENTS, read
from .concept_train import ROOT
from .continual import digest
from .reading_replay import check_split, inputs
from .studio_collect import HOME
from .twin_probe import strict


def pairs(rows):
    bank = defaultdict(lambda: [[], []])
    for row in rows:
        meta = row["meta"]
        if meta["source"] != "trajectory" or meta["side"] not in (0, 1):
            raise ValueError("not a trajectory")
        bank[meta["scene"]][meta["side"]].append(row)
    for _, siblings in sorted(bank.items()):
        for branch in siblings:
            branch.sort(key=lambda r: r["meta"]["step"])
            history = []
            for i, row in enumerate(branch):
                if (
                    row["messages"][:-1] != history
                    or row["meta"]["step"] != i
                    or row["messages"][-1]["role"] != "user"
                ):
                    raise ValueError("inconsistent branch")
                history = row["messages"] + [dict(role="assistant", content=row["target"])]
        if not siblings[0] or len(siblings[0]) != len(siblings[1]):
            raise ValueError("missing sibling")
        yield siblings


def compare(siblings, generated):
    scores = Counter(groups=1)
    both = True
    for i, (a, b) in enumerate(zip(*siblings, strict=True)):
        x, y = (strict(v["target"]) for v in (a, b))
        left, right = (strict(row[i]) for row in generated)
        ok = left == x and right == y
        both &= ok
        scores.update(turns=2, correct=int(left == x) + int(right == y))
        if a["meta"]["contrast"]:
            if x == y or a["meta"]["contrast"] != b["meta"]["contrast"]:
                raise ValueError("bad contrast")
            identical = a["messages"][-1] == b["messages"][-1]
            scores.update(
                changed=1,
                exact_both=int(ok),
                ignored=int(left == right),
                swapped=int((left, right) == (y, x)),
                identical_question=int(identical),
                exact_history=int(identical and ok),
                ignored_history=int(identical and left == right),
            )
        elif x == y:
            scores.update(stable=1, stable_both=int(ok))
        else:
            scores["unscored_pairs"] += 1
    scores["complete"] = int(both)
    return scores


def run(name, split="studio176"):
    from .batch_decode import chat_many, client_for

    if not name.isalnum() or not split.isalnum():
        raise ValueError("invalid name")
    destination = "choice_replay_" + name + "_" + split
    log = ROOT / "adapters" / (destination + ".jsonl")
    out = ROOT / "results" / (destination + ".json")
    if out.exists() or log.exists():
        raise FileExistsError(destination)
    path = ROOT / "adapters" / (name + ".pt")
    ck = digest(path)
    held = HOME / (split + ".holdout.jsonl")
    rows = list(read(held))
    audit = ROOT / "results" / ("free_" + split + "_studio160.json")
    ref = json.loads(audit.read_text(encoding="utf8"))
    if digest(held) != ref["data"]:
        raise ValueError("data changed")
    overlap = {}
    for ancestor in (*PARENTS, split):
        p = HOME / (ancestor + ".train.jsonl")
        overlap[ancestor] = dict(data=digest(p), **check_split(rows, read(p)))
    conversations = list(pairs(rows))
    client = client_for(str(path), threads=2)

    def answer(items):
        return chat_many(client, items, limit=40, batch_size=8)

    by = defaultdict(Counter)
    with log.open("x", encoding="utf8") as handle:
        for start in range(0, len(conversations), 12):
            block = conversations[start : start + 12]
            replies = inputs([rows for pair in block for rows in pair], answer)
            for j, pair in enumerate(block):
                local = replies[2 * j : 2 * j + 2]
                score = compare(pair, local)
                meta = pair[0][0]["meta"]
                for group in ("all", meta["family"]):
                    by[group].update(score)
                handle.write(
                    json.dumps(dict(scene=meta["scene"], outputs=local), ensure_ascii=False) + "\n"
                )
            handle.flush()
            print(dict(by["all"]), flush=True)
    if digest(path) != ck:
        raise RuntimeError("model changed")
    stats = dict(
        model=name,
        sha256=ck,
        split=split,
        data=digest(held),
        train=overlap,
        log=digest(log),
        source=digest(Path(__file__)),
        scores=dict(by),
        scope="Full paired same-grammar holdout. Checks for duplicate normalized prompts, first messages and scene ids. Exact generation with prior own replies. Does not establish transfer to new utterance forms.",
    )
    out.write_text(json.dumps(stats, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--name", required=True)
    p.add_argument("--split", default="studio176")
    run(**vars(p.parse_args()))

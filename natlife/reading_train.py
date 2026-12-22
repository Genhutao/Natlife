"""Native Adhara training from doubly read prose, small worlds and chat replay.

The evidence views are an offline curriculum. No evidence tags or teacher
instructions appear in the token stream. Reader performance must be measured
separately under full, learned, missing and ideal evidence conditions.
"""

import argparse
import hashlib
import json
import random
import sqlite3
from collections import Counter
from pathlib import Path

from .studio_collect import HOME
from .studio_train import examples

UNKNOWN = (
    "这段里没提到。",
    "信息不够，还不能确定。",
    "光凭这些线索还不知道。",
    "你还没说到这一点。",
    "我没找到能确定这件事的依据。",
    "还不知道。",
    "没有说清楚。",
)


def fingerprint(body):
    return hashlib.sha256("".join("".join(body).split()).encode()).hexdigest()


def prose_views(lines, qa, r, *, holdout):
    """The same partition owns all views. Unanswerable items need agreement too."""
    selected = [v for v in qa if v[1]]
    empty = [v for v in qa if not v[1]]
    if not selected:
        return
    r.shuffle(selected)
    selected.sort(key=lambda x: len(x[2]) < 2)
    turns = selected[: r.choice((1, 2, 2, 2, 3))]
    if empty and (len(turns) < 2 or r.random() < 0.55):
        turns.append(r.choice(empty))
    r.shuffle(turns)
    full = holdout or r.random() < 0.52
    must = {k - 1 for _, _, ids in turns for k in ids}
    if full:
        keep = list(range(len(lines)))
    else:
        extras = [j for j in range(len(lines)) if j not in must]
        r.shuffle(extras)
        keep = sorted(must | set(extras[: r.randint(0, 3)]))
    if not must.issubset(keep):
        raise AssertionError("omitted source")
    context = r.choice(("", "\n", "")).join(lines[j] for j in keep)
    out = [
        dict(u=(context + "\n" if k == 0 else "") + q, a=a or r.choice(UNKNOWN))
        for k, (q, a, _) in enumerate(turns)
    ]
    # Missing items are teacher-verified on the full passage. Never manufacture
    # an unknown by deleting a cited sentence that might have redundant support.
    return out, {
        "view": "complete" if full else "small",
        "paragraphs": len(lines),
        "kept": len(keep),
        "unknown": [not a for _, a, _ in turns],
        "multi": [len(ids) > 1 for _, _, ids in turns],
    }


def world(r, serial):
    """Independently phrased dialogues, interventions pair same query with changed evidence."""
    from .studio import OBJECTS, SPEAKERS
    from .synthetic_long import ADJ, BINS, SITES

    a, b, c, d = r.sample(SPEAKERS, 4)
    x, y, z, w = r.sample(SITES, 4)
    obj = r.choice(ADJ) + r.choice(OBJECTS)
    bag, case = r.sample(BINS, 2)
    rkey = serial % 5
    pick = lambda s: r.choice(s.split("|"))
    batch = []
    for truth, decoy in ((x, y), (y, x)):
        if rkey == 0:
            claim = pick(f"{d}认定{obj}藏在{decoy}|{d}猜{obj}搁在{decoy}|{d}觉得{obj}落在{decoy}")
            for p in [c, b, a][: 1 + serial % 3]:
                claim = p + pick("跟我说过|边走边念叨|在留言中讲|告诉大伙儿|写下了一句话") + f"‘{claim}’"
            base = f"{claim}。接下来有人去现场看了，找到了{obj}，地方是{truth}。"
            qa = [
                ("这是谁的猜想？我问的不是传话的人。", d),
                (f"{d}想的是哪儿？", decoy),
                ("实物找到的地方呢？", truth),
            ]
            family = "believer"
        elif rkey == 1:
            base = f"{obj}还裹在{bag}里，{bag}在{case}内。{b}出门时带着{case}，途中在{z}和{a}打了个照面，又去了{truth}，行李都没离身。{d}则守在{decoy}。"
            qa = [(f"{obj}在谁身边？", b), ("想去拿要往哪儿走？", truth), ("半道碰见过谁？", a)]
            family = "chain"
        elif rkey == 2:
            base = (
                f"原打算让{a}把{obj}留在{decoy}。等到中午，临时改了安排，实际收货在{truth}。再没动过。"
            )
            qa = [("计划里的目的地是哪里？", decoy), ("这事最终在哪儿办妥的？", truth)]
            family = "plan"
        elif rkey == 3:
            base = f"早上在{z}清点，{obj}就在那儿。晚上收工，{c}带着它回了{truth}。中间还经过{w}。有人提议改天送去{decoy}，提议还没通过。"
            qa = [
                ("截止收工，这件东西到了什么地方？", truth),
                ("回程中路过哪儿？", w),
                ("那个提议准备往哪儿送？", decoy),
            ]
            family = "sequence"
        else:
            base = f"本来约了在{decoy}把{obj}交给{a}。{a}来不了，托{d}代领，{d}在{truth}拿到了。"
            qa = [("谁到场领到了？", d), ("哪儿拿的？", truth), ("本来应该给谁？", a)]
            family = "handoff"
        if batch:
            # Keep the two histories distinct by the actual changed evidence alone.
            previous = batch[0][0]["u"].split("\n")[0]
            base = previous.replace(x, "\0").replace(y, x).replace("\0", y)
        batch.append([dict(u=(base + "\n" if k == 0 else "") + q, a=v) for k, (q, v) in enumerate(qa)])
    return family, batch


def make(tag, seed=273611, worlds=485, replay=2300):
    from .continual import digest
    from .model import load_bytebpe_tokenizer
    from .prose import joint

    tok = load_bytebpe_tokenizer()
    rng = random.Random(seed)
    splits = {"train": [], "holdout": []}
    seen = {}
    count = Counter()
    db = sqlite3.connect((HOME / "usage.sqlite3").resolve().as_uri() + "?mode=ro", uri=True)
    try:
        for uid, family, lines, qa in joint(db):
            h = fingerprint(lines)
            if h in seen:
                continue
            split = "holdout" if int(h[:8], 16) % 9 == 0 else "train"
            views = prose_views(lines, qa, rng, holdout=split == "holdout")
            if not views:
                continue
            seen[h] = split
            rows, info = views
            count[split + "_passages"] += 1
            for i, e in enumerate(examples(rows, tok, 704)):
                e["meta"] = dict(
                    scene=h,
                    source="prose1+verify1",
                    family=family,
                    view=info["view"],
                    multi=info["multi"][i],
                    unknown=info["unknown"][i],
                )
                splits[split].append(e)
    finally:
        db.close()
    for serial in range(worlds):
        family, pairs = world(rng, serial)
        h = fingerprint([p[0]["u"] for p in pairs])
        split = "holdout" if int(h[:8], 16) % 9 == 0 else "train"
        for seq in pairs:
            for e in examples(seq, tok, 704):
                e["meta"] = dict(scene=h, source="world", family=family, view="paired")
                splits[split].append(e)
    prior = HOME / "studio144.train.jsonl"
    chats = [json.loads(x) for x in prior.read_text(encoding="utf8").splitlines()]
    splits["train"].extend(rng.sample([e for e in chats if e["n"] <= 470], replay))
    report = dict(
        seed=seed,
        worlds=worlds,
        replay=replay,
        replay_sha256=digest(prior),
        groups=dict(count),
        source=digest(Path(__file__)),
    )
    inputs = {}
    for part, rows in splits.items():
        rng.shuffle(rows)
        for e in rows:
            prompt = json.dumps(e["messages"], ensure_ascii=False, sort_keys=True)
            if inputs.setdefault(prompt, part) != part:
                raise ValueError("shared prompt across split")
        dest = HOME / (tag + "." + part + ".jsonl")
        data = "".join(json.dumps(e, ensure_ascii=False, sort_keys=True) + "\n" for e in rows).encode()
        if dest.exists() and dest.read_bytes() != data:
            raise FileExistsError(dest)
        dest.write_bytes(data)
        report[part] = dict(
            items=len(rows),
            tokens=sum(e["n"] for e in rows),
            longest=max(e["n"] for e in rows),
            multiturn=sum(len(e["messages"]) > 1 for e in rows),
            sources=dict(Counter(e["meta"]["source"] for e in rows)),
            views=dict(Counter(e["meta"].get("view", "replay") for e in rows)),
            multi_evidence=sum(e["meta"].get("multi", False) for e in rows),
            unknown=sum(e["meta"].get("unknown", False) for e in rows),
            families=dict(Counter(e["meta"]["family"] for e in rows)),
            sha256=digest(dest),
        )
    return report


def run(tag, prepare=False):
    import subprocess
    import sys

    from .concept_train import ROOT
    from .continual import fit
    from .student_audit import audit

    if not tag.replace("_", "").isalnum():
        raise ValueError(tag)
    fp = ROOT / "adapters" / (tag + ".pt")
    if fp.exists():
        raise FileExistsError(fp)
    info = make(tag)
    print("snapshot", info, flush=True)
    if prepare:
        return
    parent = Path("natlife/adapters/studio144.pt")
    from .continual import digest

    ref = ROOT / "results" / ("free_" + tag + "_" + parent.stem + ".json")
    if ref.exists():
        cached = json.loads(ref.read_text(encoding="utf8"))
        if (cached["data"], cached["sha256"]) != (info["holdout"]["sha256"], digest(parent)):
            raise ValueError("different parent or data")
    else:
        subprocess.run(
            [sys.executable, "-B", "-u", "-m", "natlife.student_audit", tag, str(parent)], check=True
        )
    info["training"] = fit(
        (HOME / (tag + ".train.jsonl")).relative_to(ROOT.parent),
        fp.relative_to(ROOT.parent),
        parent=parent,
        rank=160,
        epochs=1,
        lr=0.0000125,
        batch_size=2,
        seed=18923,
        threads=4,
        checkpoint=True,
        recovery_interval=150,
    )
    (ROOT / "results" / ("train_" + tag + ".json")).write_text(
        json.dumps(info, ensure_ascii=False, indent=2) + "\n", encoding="utf8"
    )
    print("trained", info["training"], flush=True)
    audit(tag)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("tag")
    p.add_argument("--prepare", action="store_true")
    run(**vars(p.parse_args()))

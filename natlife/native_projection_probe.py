"""Matched, teacher-free generation with an online Adhara vocabulary projection."""

import argparse
import json
from collections import Counter
from hashlib import sha256

import torch

from .adhara_lora import load_lora
from .concept_train import ROOT
from .continual import digest
from .native_binding import NAME, Binder
from .native_encounter import pair
from .native_probe import decode
from .native_projection import ExperienceAdapter, LexicalProjection, projected_head
from .native_train import SEED, STORE, course, prompt
from .reading_replay import norm
from .twin_probe import strict


def trials(blocked, seen, seed, n):
    for style in ("related", "new"):
        count = 0
        for i in range(50 * n):
            records = pair(i, seed, novel=style == "new")
            clues = {norm(t.events[0]) for t in records}
            if (
                len(clues) != 2
                or blocked & clues
                or any(sha256(q.encode()).hexdigest() in seen for q in clues)
            ):
                continue
            if records[0].question != records[1].question or any(
                t.answer in t.question for t in records
            ):
                continue
            blocked.update(clues)
            yield style, records
            count += 1
            if count == n:
                break
        if count != n:
            raise ValueError("insufficient new events")


def metrics(rows):
    m = Counter()
    for row in rows:
        m["pairs"] += 1
        m["items"] += 2
        for k in ("projected", "without"):
            hits = [strict(s) == t for s, t in zip(row[k], row["targets"], strict=True)]
            m[k] += sum(hits)
            m[k + "_both"] += int(all(hits))
        m["changed"] += int(len(set(row["projected"])) == 2)
        m["addresses"] += sum(bool(k) for k in row["sources"])
        m["attributed"] += sum(
            strict(s) == t and bool(q)
            for s, t, q in zip(row["projected"], row["targets"], row["sources"], strict=True)
        )
    return dict(m)


def answer(fw, adapter, text, day, without=""):
    ids = prompt(fw.tokenizer, text)
    value = adapter.recall(text, day, without=without)
    with projected_head(fw.model, adapter.codebook, value):
        result = decode(fw, ids, live=False)
    return result, list(value.sources) if value is not None else []


def longitudinal(fw, reader, codebook):
    common = "我喜欢游泳。"
    query = "我的爱好是什么？"
    result = {}
    for label, days in (
        ("once", [1]),
        ("same", [1, 1, 1, 1, 1]),
        ("early", [1, 2, 3]),
        ("spaced", [1, 3, 5]),
        ("conflict", [1, 3, 5]),
    ):
        adapter = ExperienceAdapter(reader, codebook)
        size = []
        for i, day in enumerate(days, 1):
            adapter.observe(common, day, i)
            size.append(adapter.dynamic_parameters)
        if label == "conflict":
            adapter.observe("我喜欢摄影。", 6, 4)
        immediate = answer(fw, adapter, query, 6)
        durable = answer(fw, adapter, query, 6, "recent")
        late = answer(fw, adapter, query, days[-1] + 24)
        deleted = answer(fw, adapter, query, days[-1] + 24, "all")
        result[label] = dict(
            days=days, parameters=size, immediate=immediate, durable=durable, late=late, zero=deleted
        )
        print(label, result[label], flush=True)
    return result


@torch.inference_mode()
def run(name="studio176", reader=NAME, count=48, seed=706292, threads=2):
    from fusion.frozen import FrozenAdhara

    if min(count, seed, threads) < 1 or not name.isalnum() or not reader.replace("_", "").isalnum():
        raise ValueError("invalid option")
    report_path = ROOT / "results" / f"projection_{name}_{reader}_{seed}_{count}.json"
    if report_path.exists():
        raise FileExistsError(report_path)
    raw = STORE / (reader + ".pt")
    source = torch.load(raw, map_location="cpu", weights_only=True)
    seen = set(source["examples"])
    if sha256("".join(sorted(seen)).encode()).hexdigest() != source["meta"]["ledger"]:
        raise ValueError("ledger changed")
    for f, s in source["meta"]["sources"].items():
        if digest(ROOT / f) != s:
            raise ValueError("source changed: " + f)
    original, replay, _ = course(1392, 1060, SEED)
    blocked = {norm(t.events[0]) for twins in original for t in twins}
    blocked.update(norm(t["messages"][0]["content"]) for t in replay)
    data = list(trials(blocked, seen, seed, count))
    fw = FrozenAdhara(threads=threads).load()
    from neural.tokenizer import EOS_ID

    path = STORE / (name + ".pt")
    meta = load_lora(fw.model, path)
    if meta["unexpected"]:
        raise ValueError("unexpected adapter keys")
    fw.model.eval()
    baseline = fw.live_digest()
    model = Binder.load(reader)
    basis = LexicalProjection(fw.tokenizer, EOS_ID)
    groups = {"related": [], "new": []}
    for i, (style, twins) in enumerate(data):
        q = twins[0].question
        blank = []
        replies = []
        sizes = []
        origins = []
        for t in twins:
            adapter = ExperienceAdapter(model, basis)
            for j, event in enumerate(t.events, 1):
                adapter.observe(event, 1, j)
            reply, sources = answer(fw, adapter, q, 1)
            replies.append(reply)
            origins.append(sources)
            sizes.append(adapter.dynamic_parameters)
            blank.append(answer(fw, adapter, q, 1, "all")[0])
        if blank[0] != blank[1]:
            raise RuntimeError("control diverged")
        groups[style].append(
            dict(
                category=twins[0].category,
                question=q,
                question_in_binding_fit=sha256(norm(q).encode()).hexdigest() in seen,
                observations=[list(t.events) for t in twins],
                targets=[t.answer for t in twins],
                projected=replies,
                without=blank,
                sources=origins,
                parameters=sizes,
                query_tokens=len(prompt(fw.tokenizer, q)),
            )
        )
        if i % 6 == 5:
            print(i + 1, style, metrics(groups[style]), flush=True)
    history = longitudinal(fw, model, basis)
    if baseline != fw.live_digest() or fw.model.lm_head._forward_hooks:
        raise RuntimeError("leaked state")
    report = dict(
        name=name,
        reader=reader,
        base=fw.digest_before,
        weights=digest(path),
        reader_digest=digest(raw),
        seed=seed,
        count=count,
        scope="Synthetic extracts; events absent from the binder, paired native course and replay opening ledger. Shared grammar possible. The adapter changes lexical logits, never the pretrained W1/W2 or source history.",
        files={
            f: digest(ROOT / f)
            for f in (
                "native_projection.py",
                "native_projection_probe.py",
                "native_binding.py",
                "native_probe.py",
                "native_encounter.py",
            )
        },
        scores={k: metrics(v) for k, v in groups.items()},
        history=history,
        examples=groups,
    )
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", default="studio176")
    parser.add_argument("--reader", default=NAME)
    parser.add_argument("--count", type=int, default=48)
    parser.add_argument("--seed", type=int, default=706292)
    parser.add_argument("--threads", type=int, default=2)
    run(**vars(parser.parse_args()))

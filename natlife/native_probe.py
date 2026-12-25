"""Blinded, matched recall probes for the actual Adhara memory matrices.

Only the current query goes into generation in the fast-weight arm.
Alternatives are scored separately *after* generating, never passed as choices.
"""

import argparse
import json
from collections import Counter

import torch

from .adhara_lora import load_lora
from .concept_train import ROOT
from .continual import digest
from .distill import messages_to_prompt_ids
from .native_encounter import pair
from .native_train import SEED, STORE, course, encode, example, first
from .reading_replay import norm
from .twin_probe import strict


def cases(n, seed, forbidden):
    used = set(forbidden)
    for style in ("related", "new"):
        collected = 0
        for i in range(30 * n):
            twins = pair(i, seed, novel=style == "new")
            clues = {norm(t.events[0]) for t in twins}
            if clues & used or len(clues) != 2:
                continue
            if any(t.answer in t.question for t in twins):
                continue
            used |= clues
            yield style, twins
            collected += 1
            if collected == n:
                break
        if collected != n:
            raise ValueError("insufficient probes")


def decode(fw, prefix, *, live):
    fw._check_prompt(prefix, 12)
    out = fw.model.generate(
        prefix, max_new_tokens=12, temperature=0.0, repetition_penalty=1.0, use_live_memory=live
    )
    return fw.tokenizer.decode(out["new_token_ids"])


def compare(fw, twins, *, repeat=1, parity=False):
    model = fw.model
    batch = [encode(fw.tokenizer, t) for t in twins]
    query = batch[0][1]
    if query != batch[1][1] or batch[0][0] == batch[1][0]:
        raise AssertionError("different prompts or identical writes")
    model.sync_live_memory_from_init()
    blank = decode(fw, query, live=True)
    written = []
    explicit = []
    deltas = []
    margins = []
    diff = first(batch[0][2], batch[1][2])
    matching = []
    for j, (events, q, answer) in enumerate(batch):
        model.sync_live_memory_from_init()
        changed = 0.0
        for _ in range(repeat):
            for e in events:
                changed += model.memorize_online(e, steps=3, allow_grow=False)["weight_delta"]
        written.append(decode(fw, query, live=True))
        deltas.append(float(changed))
        # Comparisons only. Prefix contains the common subword sequence,
        # never the token discriminating one alternative from another.
        comp = torch.tensor([q + answer[:diff]])
        logits = model(comp, use_live_memory=True)["logits"][0, -1]
        margins.append((logits[answer[diff]] - logits[batch[1 - j][2][diff]]).item())
        if parity:
            independent = model(comp, recall_writes=tuple(torch.tensor([e]) for e in events) * repeat)[
                "logits"
            ][0, -1]
            matching.append((logits - independent).abs().max().item())
        model.sync_live_memory_from_init()
        seen = messages_to_prompt_ids(fw.tokenizer, example(twins[j])[0])
        explicit.append(decode(fw, seen, live=False))
    return dict(
        question=twins[0].question,
        category=twins[0].category,
        events=[list(t.events) for t in twins],
        targets=[t.answer for t in twins],
        blank=blank,
        written=written,
        explicit=explicit,
        margin=margins,
        weight_delta=deltas,
        write_tokens=[sum(map(len, x[0])) * repeat for x in batch],
        query_tokens=len(query),
        parity=matching,
    )


def summarize(rows):
    table = Counter()
    for r in rows:
        # Apply the same normalization to both sides, including abstention labels.
        y = [strict(v) for v in r["targets"]]
        if len(y) != 2 or not all(y) or y[0] == y[1]:
            raise ValueError("ambiguous labels")

        def exact(branch):
            return [strict(v) == expected for expected, v in zip(y, r[branch], strict=True)]

        a, b = exact("written"), exact("explicit")
        table.update(
            pairs=1,
            queries=2,
            explicit=sum(b),
            written=sum(a),
            blank=sum(strict(r["blank"]) == v for v in y),
            written_both=int(all(a)),
            explicit_both=int(all(b)),
            changed=int(strict(r["written"][0]) != strict(r["written"][1])),
            margin_positive=sum(v > 0 for v in r["margin"]),
            margin_both=int(min(r["margin"]) > 0),
            aligned_change=int(sum(r["margin"]) > 0),
            wrong_direction=int(sum(r["margin"]) < 0),
            different_from_blank=sum(strict(v) != strict(r["blank"]) for v in r["written"]),
            nonzero_writes=sum(v > 0 for v in r["weight_delta"]),
        )
    return dict(table)


@torch.inference_mode()
def run(name, count=36, seed=624932, repeat=1, threads=2):
    from fusion.frozen import FrozenAdhara

    if not name.isalnum() or min(count, repeat, threads) < 1:
        raise ValueError("invalid probe")
    target = ROOT / "results" / f"native_{name}_{seed}_{count}_x{repeat}.json"
    if target.exists():
        raise FileExistsError(target)
    training, regular, desc = course(1392, 1060, SEED)
    blocked = {norm(t.events[0]) for p in training for t in p}
    blocked.update(norm(t["messages"][0]["content"]) for t in regular)
    data = list(cases(count, seed, blocked))
    path = STORE / (name + ".pt")
    fw = FrozenAdhara(threads=threads).load()
    adapter = load_lora(fw.model, path)
    fw.model.eval()
    if adapter["unexpected"]:
        raise ValueError("unexpected adapter keys")
    meta = adapter["meta"]
    if meta.get("tag") == "studio192" and meta["data"] != desc:
        raise ValueError("wrong training course")
    model = fw.model
    model.sync_live_memory_from_init()
    digest0 = fw.live_digest()
    groups = {"related": [], "new": []}
    for i, (label, twins) in enumerate(data):
        result = compare(fw, twins, repeat=repeat, parity=(i % count == 0))
        groups[label].append(result)
        if i % 6 == 5 or i + 1 == len(data):
            print(i + 1, label, summarize(groups[label]), flush=True)
    model.sync_live_memory_from_init()
    if fw.live_digest() != digest0:
        raise AssertionError("live reset failed")
    report = dict(
        name=name,
        base=fw.digest_before,
        checkpoint=digest(path),
        repeat=repeat,
        seed=seed,
        count=count,
        reset=True,
        files={
            k: digest(ROOT / k) for k in ("native_probe.py", "native_train.py", "native_encounter.py")
        },
        purpose="Synthetic single-event counterfactual trials. Same question, separate real W1/W2 live writes. The text arm sees the past event. Only the current query reaches the weight arm. No chronological consolidation score. New = new vocabulary and question forms within same task classes.",
        scores={k: summarize(rows) for k, rows in groups.items()},
        groups=groups,
    )
    target.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf8")
    print("done", report["scores"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--name", required=True)
    for key, default in (("count", 36), ("seed", 624932), ("repeat", 1), ("threads", 2)):
        p.add_argument("--" + key, type=int, default=default)
    run(**vars(p.parse_args()))

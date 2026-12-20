"""Measure first-pass emotion, incident attribution, grounded response and control leakage."""

import argparse
import json
from collections import Counter, defaultdict
from datetime import date

import torch

from .affect_data import causes, partition
from .concept_train import ROOT
from .continual import digest
from .dialogue_state import MOODS, SIGNALS
from .neural_dialogue import Conversation, NeuralDialogue, voice_for
from .timeline import batch_text


def groups():
    train, unseen = partition()
    held = [(q[3], m, c) for m, c, q, _ in train]
    novel = [(s, m, c) for m, c, q, _ in unseen for s in q]
    return {"unseen_phrasings": held, "unseen_events": novel}


def assess_senses(rows, model):
    questions = [q for q, _, _ in rows]
    sense, _, *events = model.encoder.sense(
        *batch_text(questions), return_event=bool(model.encoder.events)
    )
    result = []
    for index, (text, label, event) in enumerate(rows):
        pred = SIGNALS[int(sense[index].argmax())]
        chosen = 0
        confidence = None
        if events:
            distribution = events[0][index].softmax(0)
            chosen = int(distribution.argmax())
            confidence = round(float(distribution.max()), 4)
        actual = causes().get((label, event), 0)
        result.append(
            dict(
                input=text,
                label=label,
                event=event,
                pred=pred,
                pred_score=round(float(sense[index].max()), 4),
                expected_event=actual,
                event_id=chosen,
                event_confidence=confidence,
            )
        )
    return result


def tally(results):
    counters = Counter()
    by_mood = Counter()
    totals = Counter()
    pairs = defaultdict(list)
    for i, row in enumerate(results):
        ok = row["label"] == row["pred"]
        counters["correct"] += int(ok)
        totals[row["label"]] += 1
        by_mood[row["label"]] += int(ok)
        counters["event_matched"] += int(row["event_id"] == row["expected_event"])
        counters["unsupported_event"] += int(
            bool(row["event_id"]) and row["event_id"] != row["expected_event"]
        )
        pairs[row["event"]].append((row["label"], ok))
    contrasts = [items for items in pairs.values() if len({m for m, _ in items}) > 1]
    return dict(
        n=len(results),
        **counters,
        by_mood=by_mood,
        totals=totals,
        paired_events=len(contrasts),
        all_feelings_right=sum(all(ok for m, ok in items) for items in contrasts),
    )


@torch.inference_mode()
def run(version):
    torch.set_num_threads(2)
    model = NeuralDialogue.load(version)
    report = dict(
        weights={
            name: digest(ROOT / "adapters" / (name + ".pt"))
            for name in (version, "n1_mind", voice_for(version))
        }
    )
    training, _ = partition()
    known = {reply: i + 1 for i, (_, _, _, answers) in enumerate(training) for reply in answers}
    now = date(2029, 9, 3)
    for name, rows in groups().items():
        data = assess_senses(rows, model)
        n = tally(data)
        counts = Counter()
        for row in data:
            c = Conversation(model)
            out = c.step(row["input"], now)
            reviewed = c.step(None, now)
            got = out["text"]
            origin = known.get(got, 0)
            follow = known.get(reviewed["text"], 0)
            expected = row["expected_event"]
            row.update(
                answer=got,
                role=out["role"],
                mood=out["mood"],
                source=out["source"],
                exact_voice_origin=origin,
                idle=reviewed["text"],
                idle_source=reviewed["source"],
                idle_voice_origin=follow,
            )
            counts["mood_right"] += int(row["mood"] == row["label"])
            counts["known_exact_reply"] += int(bool(expected) and origin == expected)
            counts["unsupported_exact_reply"] += int(bool(origin) and origin != expected)
            counts["relevant_idle_exact"] += int(
                bool(expected) and follow == expected and reviewed["source"] == 1
            )
            counts["unsupported_idle_exact"] += int(bool(follow) and follow != expected)
            counts["exact_repeat"] += int(got == reviewed["text"] and bool(got))
            counts["complete"] += int(bool(got) and out["ended"] and reviewed["ended"])
        n.update(counts)
        print(name, n, flush=True)
        report[name] = dict(summary=n, outputs=data)
    # Without the emotional clause, a new or reported event need not imply a particular feeling.
    neutral = [
        ("我听别人说，" + event + "。", "other", event)
        for event in dict.fromkeys(r[1] for group in partition() for r in group)
    ]
    controls = assess_senses(neutral, model)
    report["control"] = dict(
        n=len(controls),
        other=sum(r["pred"] == "other" for r in controls),
        specific_emotion=sum(r["pred"] in MOODS[1:] for r in controls),
        event_overclaim=sum(bool(r["event_id"]) for r in controls),
    )
    print("other-speaker", report["control"])
    (ROOT / "results" / ("affect_" + version + ".json")).write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf8"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("version", nargs="?", default="n1_attuned")
    run(**vars(parser.parse_args()))

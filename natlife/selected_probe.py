"""Does an Adhara2 student actually answer from an online learned selection?

This probe does not use source indices to construct model inputs. Only a
bounded set of events survives the initial pass. Refresh that set of evidence
for each turn. Preserve actual earlier questions and generated answers.
"""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from time import perf_counter

from .batch_decode import chat_many, client_for
from .concept_train import ROOT
from .continual import digest
from .distill import messages_to_prompt_ids
from .event_salience import BUDGET, MEMORY, EventSelector
from .synthetic_long import build


def prepare(selector, memory, past, question, kept=()):
    """Neither the full passage nor any gold labels are available here."""
    questions = [q for q, _ in past] + [question]
    indices = selector.recall(memory, questions)
    indices = sorted(set(kept) | set(indices))
    remaining = dict(zip(memory.indices, memory.lines, strict=True))
    evidence = "".join(remaining[i] for i in indices)
    messages = []
    for q, a in past:
        messages.append(dict(role="user", content=q))
        messages.append(dict(role="assistant", content=a))
    messages.append(dict(role="user", content=question))
    if evidence:
        messages[0]["content"] = evidence + "\n" + messages[0]["content"]
    return messages, indices


def run(name, selector, count, seed, carry=False, reword=False):
    path = ROOT / "adapters" / (name + ".pt")
    weights = ROOT / "adapters" / (selector + ".pt")
    sha = digest(path), digest(weights)
    tag = f"selected_probe_{name}_{selector}_{seed}"
    if carry:
        tag += "_carry"
    if reword:
        from .event_salience_eval_v2 import changed

        transform = changed("both")
        tag += "_reword"
    out = ROOT / "adapters" / (tag + ".jsonl")
    dest = ROOT / "results" / (tag + ".json")
    if out.exists() or dest.exists():
        raise FileExistsError(tag)
    net = client_for(str(path), threads=2)
    tok = net.fw.tokenizer
    limit = net.fw.model.config.max_seq_len
    if selector == "event_salience_v2":
        from .event_salience_v2 import EventSelectorV2

        picker = EventSelectorV2.load(weights)
    else:
        picker = EventSelector.load(weights)
    totals = Counter()
    families, levels = defaultdict(Counter), defaultdict(Counter)
    events, kept, per_read = 0, 0, []
    with out.open("x", encoding="utf8") as f:
        for i in range(count):
            scene = build(i, seed)
            lines = scene.pop("lines")
            if reword:
                lines, questions = transform(lines, [q["q"] for q in scene["questions"]])
                for q, alternative in zip(scene["questions"], questions, strict=True):
                    q["q"] = alternative
            events += len(lines)
            start = perf_counter()
            memory = picker.remember(iter(lines))
            del lines
            kept += len(memory.lines)
            per_read.append(perf_counter() - start)
            past = []
            indices = []
            for j, q in enumerate(scene["questions"]):
                messages, indices = prepare(picker, memory, past, q["q"], indices if carry else ())
                n = len(messages_to_prompt_ids(tok, messages))
                overflow = n + 32 > limit
                a = "" if overflow else chat_many(net, [messages], limit=32, batch_size=1)[0]
                past.append((q["q"], a))
                refs = set(q["sources"])
                complete = refs <= set(indices)
                clean = sorted(refs) == indices
                ok = q["expected"] in a and not any(s in a for s in q["other"])
                exact = a.strip(" 。？！.,!?\n") == q["expected"]
                stats = dict(
                    n=1,
                    input=n,
                    overflow=int(overflow),
                    selected=len(indices),
                    sources_complete=int(complete),
                    sources_exact=int(clean),
                    unopposed_string=int(ok),
                    exact=int(exact),
                    grounded=int(exact and complete),
                    exact_given_exact_sources=int(exact and clean),
                )
                for group in (totals, families[scene["kind"]], levels[scene["level"]]):
                    group.update(stats)
                record = dict(
                    i=i,
                    j=j,
                    kind=scene["kind"],
                    level=scene["level"],
                    text=a,
                    selected=indices,
                    gold=sorted(refs),
                    expected=q["expected"],
                    hit=bool(ok),
                    input=n,
                )
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
            f.flush()
            print(
                i + 1, totals["sources_exact"], totals["unopposed_string"], totals["exact"], flush=True
            )
    assert sha == (digest(path), digest(weights))
    report = dict(
        seed=seed,
        n=count,
        sha256=sha[0],
        selector_sha256=sha[1],
        context=limit,
        retained_limit=MEMORY,
        selection_limit=MEMORY if carry else BUDGET,
        carry=carry,
        reword=reword,
        seen=events,
        retained=kept,
        arm=totals,
        by_family=families,
        by_level=levels,
        source=digest(Path(__file__)),
        scope="Matched synthetic scenes. Online admission without queries. Select a new prefix for each turn, preserving previous Q/A pairs. Carry includes previously selected cues too. Exact answer and complete retrieval do not prove causal use.",
    )
    dest.write_text(json.dumps(report, indent=2) + "\n", encoding="utf8")
    print(dict(totals), "sum admission seconds", round(sum(per_read), 3), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--name", default="studio128")
    p.add_argument("--selector", default="event_salience")
    p.add_argument("--seed", type=int, default=52329)
    p.add_argument("--count", type=int, default=96)
    p.add_argument("--carry", action="store_true")
    p.add_argument("--reword", action="store_true")
    a = p.parse_args()
    if not a.name.isalnum() or not a.selector.replace("_", "").isalnum() or a.count <= 0:
        p.error("bad model or scene count")
    run(**vars(a))

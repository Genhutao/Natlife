"""Counterbalance two simultaneous bindings and compare frames with actual text."""

from collections import Counter
from pathlib import Path
from time import monotonic

import torch

from .native_span_probe import (
    NAME,
    REPORT,
    ROOT,
    digest,
    models,
    overlap,
    sources,
    strict,
    trials,
    write_report,
)
from .native_telling_probe import frames

PAIRS = (
    ("画夹", "琴谱", "椅子上", "衣柜里"),
    ("围裙", "抹布", "阳台上", "餐厅里"),
    ("扳手", "锯子", "工具箱", "铁架上"),
    ("电池", "灯泡", "小盒里", "木凳上"),
    ("邮票", "贴纸", "书房里", "桌面上"),
    ("校牌", "饭卡", "背包里", "抽屉里"),
    ("锅盖", "菜篮", "水池边", "灶台上"),
    ("睡袋", "雨披", "卧室里", "门厅里"),
)


def scenes():
    for i, (a, b, c, d) in enumerate(PAIRS):
        for swap in range(2):
            x, y = (d, c) if swap else (c, d)
            for mode in ("simple", "correction", "new"):
                events = []
                for obj, where, other in ((a, x, y), (b, y, x)):
                    fact = f"{obj}在{where}"
                    false = f"{obj}在{other}"
                    s = {
                        "simple": fact,
                        "correction": f"{false}？说颠倒了。{fact}。",
                        "new": f"便签上写着{false}，刚去看了，明明{fact}。",
                    }[mode]
                    events.append((s, f"现在{obj}放在哪儿", obj, where, other))
                yield i, swap, mode, events


def observe(rt, s):
    r = rt.write(s)
    part = (
        s[slice(*r["bounds"])] if r.get("bounds") else "" if r.get("selection") == "unsupported" else s
    )
    return dict(event=s, focus=part, fields=r["fields"], frame=next(frames(rt, [part])) if part else [])


def recover(rt, questions):
    saved = rt.snapshot()
    rt.reset()
    rt.restore(saved)
    out = [rt.generate(q) for q in questions]
    if any(not torch.equal(v, saved[k]) for k, v in rt.snapshot().items()):
        raise RuntimeError("non-passive read")
    return out


def check(rt):
    rows = []
    results = {}
    for i, swap, mode, items in scenes():
        rt.reset()
        writes = [observe(rt, s) for s, *_ in items]
        answers = recover(rt, [q for _, q, *_ in items])
        count = results.setdefault(mode, Counter())
        both = True
        for w, (_, q, obj, v, foil), answer in zip(writes, items, answers, strict=True):
            got = strict(answer["text"])
            ok = bool(answer["grounded"]) and got == v
            both &= ok
            cross = bool(answer["grounded"]) and got == foil
            count.update(
                n=1,
                written=int(bool(w["fields"])),
                exact=int(ok),
                missing=int(not answer["grounded"]),
                swapped=int(cross),
                other_wrong=int(answer["grounded"] and not ok and not cross),
            )
            rows.append(
                dict(
                    pair=i,
                    swap=swap,
                    mode=mode,
                    **w,
                    question=q,
                    object=obj,
                    value=v,
                    answer=answer["text"],
                    grounded=answer["grounded"],
                    correct=ok,
                )
            )
        count.update(scenes=1, both=int(both))
    return dict(totals=results, rows=rows)


@torch.no_grad()
def run():
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    t = monotonic()
    path = REPORT / (NAME + "_swap.json")
    if path.exists():
        raise FileExistsError(path)
    before, after, weights, ledger = models()
    audit = overlap(ledger, [v for *_, items in scenes() for x in items for v in x[:2]])
    cases = []
    for name, s, span, v, q in trials():
        if not span:
            continue
        after.reset()
        record = observe(after, s)
        answer = recover(after, [q])[0]
        cases.append(
            dict(
                case=name,
                **record,
                question=q,
                question_frame=next(frames(after, [q])),
                answer=answer["text"],
                value=v,
                grounded=answer["grounded"],
            )
        )
    arms = {}
    for tag, model in (("prior", before), ("scope", after)):
        model.reset()
        zero = model.fw.state_digest()
        arms[tag] = check(model)
        print(tag, arms[tag]["totals"], flush=True)
        model.reset()
        if model.fw.state_digest() != zero:
            raise RuntimeError("reset")
    for n in cases:
        if n["grounded"] and strict(n["answer"]) != n["value"]:
            print(n["frame"], n["answer"], n["value"])
    extra = [
        Path(__file__).name,
        "native_span_probe.py",
        "native_span.py",
        "native_span_cases.py",
        "native_coupled.py",
        "native_telling_probe.py",
    ]
    write_report(
        path,
        dict(
            sources={**sources(), **{f: digest(ROOT / f) for f in extra}},
            weights=weights,
            overlap=audit,
            diagnostics=cases,
            results=arms,
            seconds=round(monotonic() - t, 2),
            scope="Two facts coexist, then reset and restore weights only. Exact grounded answers required. Both directions of each of eight pairs. Syntax is shared within each mode. Secondary diagnostic run after fitting, not the original benchmark.",
        ),
    )


if __name__ == "__main__":
    run()

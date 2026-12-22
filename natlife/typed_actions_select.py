"""A shared inference policy with a learned formal signature and differential cost."""

from .program_actions import encode
from .program_provenance import fingerprint
from .typed_actions import Trace, risk
from .typed_actions_decode import VIEWS, alignment, choices, make_index
from .typed_actions_model import estimate
from .typed_actions_roles import adjust, infer


def select(model, signals, index):
    candidates = {}
    conditioned = dict(signals, coherent=signals["conditioned"])
    for view in VIEWS:
        for code, events in choices(model, signals, view):
            candidates.setdefault(code, (view, events))
    for code, events in choices(model, conditioned, "typed", width=4):
        candidates.setdefault(code, ("formal", events))

    def scores(code, events, source):
        trace = Trace(code, signals["args"], signals["result"])
        cost = risk(trace, model["penalty"])
        consistency = alignment(events, index, signals)
        condition = alignment(events, index, conditioned)
        strength = signals["role_confidence"]
        arity_weight = 0.75 if signals["explicit"] else 0.15 + 0.6 * strength
        rank = 0.64 * consistency + 0.36 * condition - 0.28 * max(0, cost - 0.11)
        rank -= arity_weight * trace.bad["arity"] + 0.045 * trace.bad["unused"]
        return rank, cost, trace, source

    table = {
        code: scores(code, events, mode) for code, (mode, events) in candidates.items()
    }
    for candidate in sorted(table, key=lambda code: table[code][0], reverse=True)[:5]:
        _, penalty, trace, _ = table[candidate]
        if penalty <= 0.12:
            continue
        for revised in trace.repairs(limit=4):
            if revised in table:
                continue
            record = scores(revised, encode(revised)[1], "rebind")
            if record[1] < penalty:
                table[revised] = record
    answer = max(table, key=lambda code: table[code][0], default="")
    diag = {
        "proposals": len(table),
        "formals": len(signals["args"]),
        "explicit": signals["explicit"],
        "role_confidence": signals["role_confidence"],
    }
    if answer:
        rank, penalty, trace, mode = table[answer]
        diag.update(
            mode=mode,
            score=round(rank, 5),
            risk=round(penalty, 5),
            conflicts={name: n for name, n in trace.bad.items() if n},
        )
    return answer, diag


def generate(model, questions):
    index = make_index(model)
    counts, roles = infer(model["roles"], questions)
    for q, raw, c, r in zip(
        questions, estimate(model, questions), counts, roles, strict=True
    ):
        signals = adjust(model, raw, c, r)
        answer, diag = select(model, signals, index)
        yield {"question_sha256": fingerprint(q), "answer": answer, "diag": diag}

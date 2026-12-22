"""One policy for all tasks, with optional shape guidance and rebinding."""

from collections import Counter
from heapq import heappop, heappush

from . import program_actions_model as base
from .construct_eval import clean
from .program_actions import Grammar, Invalid, encode
from .program_provenance import fingerprint
from .typed_actions import ShapedGrammar, Trace, risk
from .typed_actions_model import estimate

VIEWS = ("raw", "human", "coherent", "semantic", "typed")


def choices(model, signals, mode, width=2):
    """Best-first action alternatives. A typed pass only constrains formals."""
    values = signals["coherent" if mode == "typed" else mode]
    pending = [(0.0, ())]
    for _ in range(width):
        if not pending:
            break
        distance, prefix = heappop(pending)
        policy = base.NextAction(model, values, prefix)

        def typed_step(slot, tag, allowed, policy=policy):
            if slot == "root":
                return policy(
                    slot, tag, lambda a: allowed(a) and a[1] == len(signals["args"])
                )
            return policy(slot, tag, allowed)

        grammar = (
            ShapedGrammar(typed_step, signals["args"])
            if mode == "typed"
            else Grammar(policy)
        )
        try:
            code = grammar.start()
            if clean(code):
                yield code, tuple(grammar.events)
        except (Invalid, RecursionError):
            pass
        for gap, branch in policy.alternatives:
            heappush(pending, (distance + gap + 0.02, branch))


def make_index(model):
    return (
        {a: i for i, a in enumerate(model["tokens"])},
        {
            key: {token: col for token, col, _ in values}
            for key, values in model["table"].items()
        },
    )


def alignment(events, index, signals):
    lookup, table = index
    history = []
    totals = Counter()
    hits = Counter()
    weights = Counter()
    used = Counter()
    for slot, tag, action in events:
        token = lookup.get(action, -7)
        for key in base.contexts(slot, tag, history, (1, 3, 6, 9)):
            if not key[1]:
                continue
            length = len(key[2])
            column = table.get(key, {}).get(token)
            totals[length] += 1
            if column is None:
                continue
            hits[length] += 1
            for name in ("raw", "human", "coherent", "semantic"):
                weights[name] += min(
                    1.0, max(0.0, signals[name][column] - used[key, token])
                )
            used[key, token] += 1
        history.append(base.history_token(action, token))
    n = max(1, sum(totals.values()))
    support = sum(hits.values()) / n
    raw, human, coherent, semantic = (
        weights[name] / n for name in ("raw", "human", "coherent", "semantic")
    )
    return (
        0.42 * raw + 0.30 * human + 0.14 * coherent + 0.14 * semantic + 0.17 * support
    )


def decode(model, signals, index):
    candidates = {}
    for view in VIEWS:
        for code, events in choices(model, signals, view):
            if code not in candidates:
                candidates[code] = (events, view)
    table = {}
    proposals = list(candidates.items())
    for code, (events, view) in proposals:
        trace = Trace(code, signals["args"], signals["result"])
        cost = risk(trace, model["penalty"])
        score = alignment(events, index, signals)
        table[code] = (score, cost, trace, view)
    untyped = [s for s, (_, view) in candidates.items() if view != "typed"]
    # A repair must lower independently predicted risk. It may only substitute an
    # in-scope symbol for a reference with a known conflict.
    for candidate in sorted(table, key=lambda s: table[s][0], reverse=True)[:4]:
        _, old, trace, _ = table[candidate]
        if not trace.fix or not old:
            continue
        for code in trace.repairs(limit=3):
            if code in table:
                continue
            proposed = Trace(code, signals["args"], signals["result"])
            cost = risk(proposed, model["penalty"])
            if cost >= old:
                continue
            score = alignment(encode(code)[1], index, signals)
            table[code] = (score, cost, proposed, "rebind")

    def quality(key, typed):
        score, cost, trace, _ = table[key]
        if typed:
            missing = trace.bad["arity"]
            score -= 0.26 * cost + (0.5 if signals["explicit"] else 0.12) * missing
            score -= 0.06 * min(3, trace.bad["unused"])
        return score

    def pick(live, typed):
        answer = max(live, key=lambda s: quality(s, typed), default="")
        info = {
            "proposals": len(live),
            "formals": len(signals["args"]),
            "explicit": signals["explicit"],
        }
        if answer:
            score, penalty, trace, mode = table[answer]
            info.update(
                mode=mode,
                risk=round(penalty, 5),
                score=round(score, 5),
                conflicts={name: n for name, n in trace.bad.items() if n},
            )
        return answer, info

    return pick(untyped, False), pick(list(table), True)


def generate(model, questions):
    index = make_index(model)
    for q, signals in zip(questions, estimate(model, questions), strict=True):
        _, (answer, diag) = decode(model, signals, index)
        yield {"question_sha256": fingerprint(q), "answer": answer, "diag": diag}


def compare(model, questions):
    branches = {"previous": [], "coherence": [], "typed": []}
    index = make_index(model)
    for i, (q, signals) in enumerate(
        zip(questions, estimate(model, questions), strict=True)
    ):
        old = base.decode(model, signals["raw"], width=7)
        coherent, typed = decode(model, signals, index)
        for branch, (answer, diag) in zip(
            branches.values(), (old, coherent, typed), strict=True
        ):
            branch.append(
                {"question_sha256": fingerprint(q), "answer": answer, "diag": diag}
            )
        if i % 6 == 5:
            print("decoded", i + 1, flush=True)
    return branches

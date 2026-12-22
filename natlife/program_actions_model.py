"""Question-conditioned autoregressive backoff model over AST actions.

Each local event is (field, short suffix of actions, next action). An event
must have multiple alpha-distinct witnesses. Ridge regression estimates the
number of times to consume it, alongside arity and argument-use features.
No program identifiers, retrieval index, source text, or complete paths are
required by inference. All generation uses the same grammar and parameter map.
"""

import math
from collections import Counter, defaultdict
from dataclasses import dataclass
from heapq import heappop, heappush

import torch

from .construct_eval import clean
from .construct_projection import matrix, normalize, phrases
from .induction_codec import ARGS, DIM, signature
from .induction_interface import VARIABLE, view
from .program_actions import Grammar, Invalid, encode, replay, require
from .program_provenance import fingerprint, structural

ORDERS = (0, 1, 3, 6, 9)
MIN_SUPPORT = 2
CAPACITY = 3584
RIDGE = 0.035


def features(question):
    """Mention features retain relative argument order while hiding identifier names."""
    # Raw and anonymous views let short arithmetic and relational contexts transfer.
    grams = phrases(question)
    flat = "".join(VARIABLE.sub("§", question).split())
    for n in (2, 3, 4, 5, 6):
        for k in range(len(flat) - n + 1):
            part = flat[k : k + n]
            if "§" in part:
                grams["#" + part] = 1
    names, bags, meta = view(question)
    # Preserve local mention contexts in addition to the anonymized full text.
    grams["arity/" + str(min(len(names), ARGS))] = 1
    for i, (terms, fields) in enumerate(zip(bags[1:], meta[1:], strict=True)):
        if i >= ARGS:
            break
        for term in terms:
            grams[f"arg{i}/{term}"] = 1
        for j in (1, 3, 5):
            grams[f"pos{i}/{j}/{int(fields[j] * 4)}"] = 1
    return grams


def history_token(action, token):
    # The next node can reuse a local grammar continuation across operators.
    return {"op": -2, "relation": -3}.get(action[0], token)


def abstract_token(action, token):
    if action[0] == "load":
        return -4 if action[1].startswith("a") else -5
    if action[0] == "write":
        return -6
    return history_token(action, token)


def contexts(slot, tag, past, orders, abstract=()):
    yield slot, "", ()
    for k in orders:
        history = tuple(past[-k:]) if k else ()
        if k > len(past):
            history = (-1,) * (k - len(past)) + history
        yield slot, tag, history
    if abstract and slot in ("math", "compare", "expr"):
        for k in (3, 6):
            if len(abstract) >= k:
                yield slot, "*", tuple(abstract[-k:])


def normalize_rows(rows, validate=True):
    """Collapse both the repository alpha screen and lexical-scope canonical form."""
    groups, seen, rejected = {}, {}, Counter()
    for q, source, _ in rows:
        if source not in seen:
            try:
                code, events = encode(source)
            except Invalid as ex:
                rejected[str(ex).split(" (")[0]] += 1
                seen[source] = None
            else:
                if validate:
                    require(
                        replay(events) == code and encode(code) == (code, events),
                        "round trip",
                    )
                seen[source] = (structural(source), fingerprint(code), code, events)
        if seen[source] is None:
            continue
        alpha, canonical, code, events = seen[source]
        if alpha not in groups:
            groups[alpha] = (canonical, code, events, {})
        groups[alpha][3][q] = None
    merged = {}
    for key, code, events, prompts in groups.values():
        if key not in merged:
            merged[key] = (code, events, {})
        merged[key][2].update(prompts)
    programs = [(code, events, list(texts)) for code, events, texts in merged.values()]
    return programs, {
        "rejected": dict(rejected),
        "total_sources": len(seen),
        "alpha_groups": len(groups),
        "programs": len(programs),
        "prompts": sum(len(t) for _, _, t in programs),
    }


def train_events(programs, orders):
    tokens = sorted({a for _, events, _ in programs for _, _, a in events}, key=repr)
    index = {a: j for j, a in enumerate(tokens)}
    by_event = defaultdict(list)
    for i, (_, events, _) in enumerate(programs):
        local = Counter()
        past, abstract = [], []
        for slot, tag, a in events:
            token = index[a]
            for key in contexts(slot, tag, past, orders, abstract):
                local[key, token] += 1
            past.append(history_token(a, token))
            abstract.append(abstract_token(a, token))
        for key, count in local.items():
            by_event[key].append((i, count))
    # Coalesce identical target columns during fitting only.
    patterns, table, supported = {}, defaultdict(list), set()
    for (key, token), counts in by_event.items():
        if len(counts) < MIN_SUPPORT:
            continue
        pattern = tuple(counts)
        column = patterns.setdefault(pattern, len(patterns))
        supported.add(token)
        table[key].append((token, column, len(counts)))
    # Unsupported primitive labels cannot be emitted or included in the saved vocabulary.
    kept = sorted(supported)
    remap = {token: k for k, token in enumerate(kept)}
    remap.update({i: i for i in range(-6, 0)})
    transitions = {
        (slot, tag, tuple(remap[j] for j in seq)): [
            (remap[j], c, n) for j, c, n in values
        ]
        for (slot, tag, seq), values in table.items()
    }
    y = torch.zeros((len(programs), len(patterns) + ARGS + DIM))
    for pattern, column in patterns.items():
        idx, counts = zip(*pattern, strict=True)
        y[list(idx), column] = torch.tensor(counts, dtype=y.dtype)
    for i, (code, _, _) in enumerate(programs):
        count, bits = signature(code)
        y[i, len(patterns) + count - 1] = 1.0
        y[i, -DIM:] = torch.tensor(bits)
    return [tokens[j] for j in kept], transitions, y


def regress(programs, targets, capacity):
    texts = [(i, text) for i, (_, _, qs) in enumerate(programs) for text in qs]
    # Feature document frequency counts programs, not copies of a paraphrase.
    df = Counter()
    for _, _, prompts in programs:
        df.update(sorted({s for q in prompts for s in features(q)}))
    words = [k for k, n in df.most_common() if n >= MIN_SUPPORT]
    names = [w for w in words if w.startswith(("arg", "pos", "arity/"))][
        : capacity // 8
    ]
    symbolic = [w for w in words if w.startswith("#")][: capacity // 5]
    words = list(dict.fromkeys(names + symbolic + words))[:capacity]
    vocab = {w: i for i, w in enumerate(words)}
    weight = torch.tensor(
        [math.sqrt(math.log((len(programs) + 1) / (df[w] + 1)) + 0.15) for w in vocab]
    )
    # Accumulate X'X and X'Y by blocks so the memory bound does not grow with paraphrase count.
    gram = torch.zeros((len(vocab), len(vocab)))
    xgroup = torch.zeros((len(vocab), len(programs)))
    for start in range(0, len(texts), 384):
        batch = texts[start : start + 384]
        raw = matrix([features(text) for _, text in batch], vocab)
        x = normalize(raw.gt(0).float(), weight)
        gram.addmm_(x.T, x)
        xgroup.index_add_(1, torch.tensor([i for i, _ in batch]), x.T)
    gram.diagonal().add_(RIDGE)
    fit = torch.cholesky_solve(xgroup, torch.linalg.cholesky(gram))
    coeff = fit @ targets
    require(torch.isfinite(coeff).all().item(), "nonfinite transition weights")
    return {"vocab": vocab, "weight": weight, "coeff": coeff}


def train(rows, *, orders=ORDERS, capacity=CAPACITY):
    programs, stats = normalize_rows(rows)
    require(len(programs) >= MIN_SUPPORT, "too few distinct programs")
    tokens, table, targets = train_events(programs, orders)
    mapping = regress(programs, targets, capacity)
    stats.update(
        action_types=len(tokens),
        contexts=len(table),
        events=sum(map(len, table.values())),
        total_actions=sum(len(e) for _, e, _ in programs),
        max_actions=max(len(e) for _, e, _ in programs),
        text_features=len(mapping["vocab"]),
        learned_coefficients=mapping["coeff"].numel(),
        outputs=targets.size(1),
        ridge=RIDGE,
        orders=list(orders),
        minimum_program_support=MIN_SUPPORT,
    )
    return {
        "tokens": tokens,
        "table": table,
        "mapping": mapping,
        "orders": list(orders),
    }, stats


def predict(model, questions):
    projection = model["mapping"]
    x = matrix([features(q) for q in questions], projection["vocab"])
    values = normalize(x.gt(0).float(), projection["weight"]) @ projection["coeff"]
    scale = values[:, -ARGS - DIM : -DIM].sum(1, keepdim=True).clamp(min=0.20, max=1.4)
    return (values / scale).tolist()


@dataclass
class Candidate:
    answer: str
    score: float
    steps: int
    choices: int
    backoffs: int


class NextAction:
    def __init__(self, model, values, prefix, *, conditioned=True):
        self.model = model
        self.values = values
        self.prefix = prefix
        self.conditioned = conditioned
        self.past = []
        self.history = []
        self.abstract = []
        self.used = Counter()
        self.alternatives = []
        self.cost = 0.0
        self.backoffs = 0
        self.choices = 0
        self.coverage = 0.0

    def __call__(self, slot, tag, allowed):
        table = self.model["table"]
        tokens = self.model["tokens"]
        votes, good = Counter(), {}
        present = []
        longest = -1
        for key in contexts(
            slot, tag, self.history, self.model["orders"], self.abstract
        ):
            choices = table.get(key)
            if choices is None:
                continue
            valid = []
            for j, column, count in choices:
                if j not in good:
                    good[j] = allowed(tokens[j])
                if good[j]:
                    repeats = self.used[key, j]
                    prediction = max(0.0, self.values[column] - repeats)
                    valid.append((j, prediction, count, repeats))
            if not valid:
                continue
            longest = len(key[2]) if key[1] else -1
            total = sum(n for _, _, n, _ in valid)
            confidence = (
                max(min(1.0, y) for _, y, _, _ in valid) if self.conditioned else 0.0
            )
            mass = sum(y**2 for _, y, _, _ in valid)
            weight = (1.0 + longest) ** 4 + 0.02
            if key[1] == "*":
                weight *= 4.0 if slot in ("math", "compare") else 0.4
            for j, y, count, used in valid:
                broad = count / total / (1 + used)
                local = y**2 / max(mass, 1e-9)
                if self.conditioned:
                    contribution = confidence**1.5 * local + 0.004 * broad
                else:
                    contribution = broad
                votes[j] += weight * contribution
            present.append((key, valid))
        require(bool(votes), "no legal action")
        if slot in ("math", "compare") and self.conditioned:
            # Surface an imported operator even when its surrounding syntax is new.
            prior = sum(votes.values())
            strength = max(min(1.0, y) for _, y, _, _ in present[-1][1])
            unmet = max((y for _, y, _, _ in present[0][1]), default=0.0)
            for token, y, _, _ in present[0][1]:
                global_prior = min(1.0, y) ** 2 * min(1.0, y / max(1.0, unmet))
                votes[token] = (
                    votes[token] + (0.02 + (1.0 - strength) ** 2) * prior * global_prior
                ) * (0.01 + min(1.0, y) ** 2)
        ranking = sorted(votes, key=lambda j: (-votes[j], j))
        j = (
            self.prefix[len(self.past)]
            if len(self.past) < len(self.prefix)
            else ranking[0]
        )
        require(j in votes, "prefix drift")
        if len(ranking) > 1:
            self.choices += 1
            if len(self.past) >= len(self.prefix):
                for alt in ranking[1:3]:
                    ratio = math.log((votes[ranking[0]] + 1e-12) / (votes[alt] + 1e-12))
                    if ratio < 3.5:
                        self.alternatives.append((ratio, (*self.past, alt)))
        self.cost -= math.log((votes[j] + 1e-12) / (sum(votes.values()) + 1e-12))
        if longest < 1:
            self.backoffs += 1
        for key, ranks in present:
            for token, prediction, _, _ in ranks:
                if token == j:
                    self.used[key, j] += 1
                    if key[1] not in ("", "*") and len(key[2]) == 3:
                        self.coverage += min(1.0, prediction)
        self.past.append(j)
        self.history.append(history_token(tokens[j], j))
        self.abstract.append(abstract_token(tokens[j], j))
        return tokens[j]

    def finish(self, code):
        n, flags = signature(code)
        arity = self.values[-ARGS - DIM : -DIM][n - 1]
        roles = self.values[-DIM:]
        diff = sum(
            (min(1.0, max(0.0, p)) - y) ** 2 for p, y in zip(roles, flags, strict=True)
        )
        steps = len(self.past)
        score = (-self.cost + 0.25 * self.coverage) / steps
        if self.conditioned:
            mismatch = 0.0
            for slot in ("root", "stmt", "expr", "math", "compare", "name", "target"):
                key = slot, "", ()
                for token, col, _ in self.model["table"].get(key, ()):
                    mismatch += abs(self.used[key, token] - max(0.0, self.values[col]))
            score += 0.10 * arity - 0.017 * diff - 1.25 * mismatch / steps
        return Candidate(code, score, steps, self.choices, self.backoffs)


def decode(model, values, *, width=5, conditioned=True):
    """Limited best-first branching on low-margin actions. No execution or verifier feedback."""
    candidates = {}
    pending = [(0.0, ())]
    attempts = 0
    for _ in range(width):
        if not pending:
            break
        distance, prefix = heappop(pending)
        policy = NextAction(model, values, prefix, conditioned=conditioned)
        attempts += 1
        try:
            proposal = Grammar(policy).start()
            if clean(proposal):
                candidates[proposal] = policy.finish(proposal)
        except (Invalid, RecursionError):
            pass
        for gap, branch in policy.alternatives:
            heappush(pending, (distance + gap + 0.02, branch))
    best = max(
        candidates.values(),
        key=lambda c: c.score,
        default=Candidate("", -99.0, 0, 0, 0),
    )
    diag = {
        "actions": best.steps,
        "decisions": best.choices,
        "backoffs": best.backoffs,
        "explored": attempts,
        "valid_unique": len(candidates),
        "score": round(best.score, 6),
    }
    return best.answer, diag


def generate(model, questions, **kwargs):
    estimates = (
        predict(model, questions)
        if kwargs.get("conditioned", True)
        else [[0.0] * model["mapping"]["coeff"].size(1)] * len(questions)
    )
    for q, scores in zip(questions, estimates, strict=True):
        answer, diag = decode(model, scores, **kwargs)
        yield {"question_sha256": fingerprint(q), "answer": answer, "diag": diag}

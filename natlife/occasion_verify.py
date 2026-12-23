"""Optional read-only evidence check for an OccasionBank.

Use after advance and before ordinary episode routing. A failed match on a
qualified clue never falls through to a broader query or to a memory write.
Only the old episode pointer and numeric search cues survive a turn.
"""

from dataclasses import dataclass, replace
from datetime import date

from .occasion_bank import Focus, Outcome
from .occasion_dialogue import NAMES, Recall
from .occasion_hint import GROUPS
from .occasion_hint_index import classify, direction
from .occasion_verify_model import Verifier

NAME = "occasion_verify_v6"


def attach(bank, name=NAME):
    bank.verify = Verifier.load(name)
    return bank


@dataclass(frozen=True)
class Checked(Outcome):
    act: str = ""
    negative: bool = False
    comparison: str = ""


def _focus(bank, current, target):
    """A live episode id is more specific than a new query for a similar row."""
    focus = current.focus
    if focus and focus.habit:
        return None
    origin = focus.episode if focus else current.previous
    if not origin:
        return None
    row = next((e for e in current.rows if e.turn == origin), None)
    if row is None or bank.retained((row,), current.day, current.turn)[0] < 0.16:
        return None
    anchors = tuple(c for c in row.cells if c.field != target)
    ns = replace(
        current, previous=0, focus=Focus(target, anchors, current.turn, current.day, episode=row.turn)
    )
    witness = row.get(target)
    if witness is None:
        # The pointer still identifies the episode for a subsequent question.
        return ns, Outcome("missing", target, episode=row.turn)
    return ns, Outcome(
        "answer",
        target,
        bank.decode(witness),
        witness.witnesses,
        trace=((target, witness.witnesses),),
        displaced=witness.old,
        trust=row.reliability,
        episode=row.turn,
    )


def _check(state, out, frame, candidate, family):
    if out.status not in ("answer", "missing", "unverified"):
        return state, out
    if out.status != "answer":
        relation = "unknown"
    elif candidate is None:
        relation = ""
    else:
        observed = next(e for e in state.rows if e.turn == out.episode).get(out.field)
        match = observed.concept == family if family else out.value == candidate
        relation = "same" if match else "different"
    return state, Checked(**vars(out), act=frame.act, negative=frame.negative, comparison=relation)


def _located(state, out):
    """Keep an already visited, uniquely addressed row with a missing target.

    A single-entry posting that the search actually opened and visited
    certifies there cannot be a second match. Never widen to a new probe,
    inspect an unvisited event, or reuse an old focus on a failed condition.
    """
    if out.status != "missing" or out.episode or not state.focus:
        return state, out
    anchors = state.focus.anchors
    by_field = {a.field: a for a in anchors}
    for field, visits in zip(out.probes, out.visits, strict=True):
        if not visits:
            continue
        ids = state.postings.get(by_field[field].address, ())
        if len(ids) != 1:
            continue
        row = state.rows[ids[0]]
        if row.get(out.field) is None and all(
            (value := row.get(a.field)) is not None and float(value.key @ a.key) > 0.975 for a in anchors
        ):
            focus = replace(state.focus, episode=row.turn)
            return replace(state, focus=focus), replace(out, episode=row.turn)
    return state, out


def _other_domain(bank, text, frame):
    """A rejection by the meal reader cannot veto an independently read activity.

    A high-confidence non-meal predicate, a feeling target, or a bounded
    time refinement belongs to the original reader. Check a claimed activity
    category on its own predicate before handing off a competing category.
    """
    item = bank.reader.read(text)
    if not item or item.confidence < 0.78:
        return False
    attrs = item.attrs()
    if item.action in ("record", "append", "amend"):
        return (
            frame.act not in ("ask", "check")
            and "food" not in attrs
            and ("activity" in attrs or "feeling" in attrs)
        )
    if item.action not in ("query", "narrow", "habit"):
        return False
    if item.target in ("activity", "feeling") or "feeling" in attrs:
        return True
    if "food" in attrs or item.weather:
        return False
    if "activity" not in attrs:
        return item.days_ago >= 0 or bool(item.period)
    hint = bank.hint.infer(text) if bank.hint is not None else None
    if not hint or hint.mode not in ("general", "specific"):
        return True
    return hint.field == "activity" and classify(bank.hint, "activity", attrs["activity"]) == hint.code


def resolve(bank, current, text, budget):
    """Return None to defer. An explicit (state, None) suppresses an unsafe write."""
    net = getattr(bank, "verify", None)
    if net is None:
        return None
    frame = net.infer(text)
    if frame is None:
        return None
    clear = replace(current, focus=None, previous=0), None
    if frame.food == "none" and (frame.act == "block" or not frame.reliable):
        if _other_domain(bank, text, frame):
            return None
    if frame.act == "block":
        return clear if frame.confidence >= 0.94 else None
    target = frame.target
    values = frame.fields(current.day)
    candidate = values.pop(target, None)
    # A question alone may not establish either an event or a referent.
    if not current.rows:
        return clear if frame.act in ("ask", "check") or frame.confidence >= 0.90 else None
    if not frame.reliable or target == "none" or (frame.act == "ask") != (candidate is None):
        if frame.act == "check" or (frame.act == "claim" and frame.confidence >= 0.9):
            return clear
        if frame.act == "ask":
            # A conflicted parse must not turn the question into a new
            # observation, even when the proposed field itself is uncertain.
            old = bank.reader.read(text)
            if old and old.action in ("record", "append", "amend"):
                return clear
        return None
    if frame.act == "ask" and frame.food == "none" and values:
        # Let the literal reader keep any extra non-meal predicate, such
        # as "playing badminton", and its normal lazy-search continuation.
        return None
    family = GROUPS.index(frame.food) if frame.food not in ("none", "exact") else 0
    if family:
        lexical = candidate if target == "food" else values["food"]
        # Require an independent classification of the isolated noun. An
        # activity like drinking tea cannot become a meal through context.
        if bank.hint is None or classify(bank.hint, "food", lexical) != family:
            return None if frame.act == "ask" else clear
    if values:
        try:
            anchors = tuple(
                direction(family, (current.turn,))
                if field == "food" and family
                else bank.cell(field, value, current.turn)
                for field, value in values.items()
            )
        except ValueError:
            return clear
        focus = Focus(target, anchors, current.turn, current.day)
        ns, out = bank.answer(current, focus, budget=budget)
        ns, out = _located(ns, out)
    else:
        previous = _focus(bank, current, target)
        if previous is None:
            return clear
        ns, out = previous
    return _check(ns, out, frame, candidate, family if target == "food" else 0)


def present(model, state, out):
    """Report only the witnessed value. Negated questions get an unambiguous restatement."""
    if not isinstance(out, Checked):
        return None
    row = next((e for e in state.rows if e.turn == out.episode), None)
    episode_sources = tuple(sorted({w for c in row.cells for w in c.witnesses})) if row else ()
    missing = ""
    if out.status == "missing":
        missing = "field_not_recorded" if row else "no_matching_episode"
    elif out.status == "unverified":
        missing = "unverified"
    details = {
        "event": out.status,
        "field": out.field,
        "confidence": out.trust,
        "probes": out.probes,
        "visits": out.visits,
        "discovered": out.discovered,
        "trace": out.trace,
        "revised": out.displaced,
        "habit": False,
        "verification": out.comparison,
        "act": out.act,
        "negated": out.negative,
        "episode": out.episode,
        "episode_sources": episode_sources,
        "missing_reason": missing,
        "missing_field": out.field if missing == "field_not_recorded" else "",
    }
    if out.comparison == "unknown":
        if out.episode:
            message = f"你之前没提到那次的{NAMES[out.field]}，我不知道。"
        else:
            message = f"我没找到能对上这些线索的记录，无法确认那次的{NAMES[out.field]}。"
    else:
        value = out.value
        if out.field == "day":
            ago = state.day - int(value)
            value = (
                ("今天", "昨天", "前天")[ago]
                if 0 <= ago < 3
                else date.fromordinal(int(value)).isoformat()
            )
        if not out.comparison:
            return Recall(f"那次是{value}。", out.sources, details)
        message = {
            "person": f"你之前说，跟你一起的是{value}。",
            "place": f"你之前说，那次去的是{value}。",
            "food": f"你之前提到的是{value}。",
            "weather": f"你之前提到的天气是{value}。",
            "period": f"你之前说是在{value}。",
            "day": f"你之前说的是{value}。",
        }[out.field]
        if out.act == "claim" and (out.comparison == "same") == out.negative:
            message = "这和之前的记录有出入。" + message
    return Recall(message, out.sources, details)

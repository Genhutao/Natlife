"""Secondary category edges share the lifespan and provenance of a lexical cell.

No chat text is retained. Category addresses are derived at admission and
again on profile load. Narrowing to a specific food or activity requires
an exact lexical witness; a class match alone can never prove it.
"""

from dataclasses import replace

import torch

from .occasion_bank import Cell, Focus
from .occasion_hint import FOOD_END, GROUPS
from .occasion_model import WORDS


def classify(net, field, value):
    d = net.infer(value)
    if d and d.mode == "value" and d.field == field and min(d.scores[:2]) >= 0.95:
        return d.code
    return 0


def direction(code, witnesses, old=()):
    v = torch.zeros(1, len(GROUPS))
    v[0, code] = 1.0
    return Cell("food_family" if code < FOOD_END else "activity_family", v, witnesses, old)


def restore_action(bank, item, hint, text):
    """Only repair a missing or fragmented action on an admitted observation."""
    if hint.field != "activity" or len(hint.value) < 2:
        return None
    if hint.scores[-1] < 0.88:
        # A second boundary decoder can supply an independent witness.
        # Demand agreement on observation, date and the *full* predicate.
        parser = getattr(bank, "clause", None)
        other = parser.read(text) if parser is not None else None
        if (
            other is None
            or other.action != "record"
            or other.confidence < 0.95
            or other.days_ago != item.days_ago
            or other.attrs().get("activity") != hint.value
            or "food" in other.attrs()
            or any(other.attrs().get(k) != item.attrs().get(k) for k in ("person", "place"))
        ):
            return None
    fields = item.attrs()
    if fields.get("activity") == hint.value:
        return None
    if "food" in fields:
        # The action must supply independent content, e.g. a missing
        # predicate. A coarse class attached to exactly the same span
        # cannot overwrite the primary observation's field.
        if "activity" in fields or fields["food"] == hint.value or fields["food"] not in hint.value:
            return None
        del fields["food"]
    if "activity" in fields and fields["activity"] not in hint.value:
        return None
    if classify(bank.hint, hint.field, hint.value) != hint.code:
        return None
    fields[hint.field] = hint.value
    return replace(item, words=tuple(fields.get(n, "") for n in WORDS))


def associate(bank, current, text, intent, confidence, budget):
    hint = bank.hint.infer(text)
    if not hint or hint.mode == "value" or min(hint.scores[:3]) < 0.94:
        return None
    if hint.mode == "record" and (intent != "new" or confidence < 0.85):
        return None
    parser = getattr(bank, "clause", None) if hint.mode in ("general", "specific") else None
    parsed = (parser if parser is not None else bank.reader).read(text)
    if parsed is None:
        return None
    if hint.mode == "record":
        if parsed.action != "record" or parsed.confidence < 0.78:
            return None
        revised = restore_action(bank, parsed, hint, text)
        if revised is None:
            return None
        try:
            new, row = bank.store(current, revised, 0.5)
        except ValueError:
            return None
        if row is None:
            return None
        from .occasion_bank import Outcome

        return new, Outcome("record", "none", sources=(current.turn,), trust=parsed.confidence)
    if parsed.action != "query" or hint.target != parsed.target or parsed.confidence < 0.68:
        return None
    try:
        anchors = bank.unpack(parsed, current.day, current.turn, False)
    except ValueError:
        return None
    target = hint.target
    if target in anchors:
        return None
    field = hint.field
    supplied = parsed.attrs().get(field)
    if field == "activity" and "food" in anchors and parsed.attrs()["food"] in hint.value:
        if supplied is not None or hint.scores[-1] < 0.88:
            return None
        del anchors["food"]
    if hint.mode == "specific":
        # A qualified cue is never widened on a failed exact match.
        if supplied is None or (supplied != hint.value and supplied in hint.value):
            if (
                not hint.value
                or hint.scores[-1] < 0.84
                or classify(bank.hint, field, hint.value) != hint.code
            ):
                return replace(current, focus=None, previous=0), None
            try:
                anchors[field] = bank.cell(field, hint.value, current.turn)
            except ValueError:
                return None
    else:
        if supplied and supplied != hint.value and supplied not in hint.value:
            # The two heads disagree on the extent of this operand.
            return None
        if supplied and supplied == hint.value and not classify(bank.hint, field, supplied):
            return None
        anchors.pop(field, None)
        addr = direction(hint.code, (current.turn,))
        anchors[addr.field] = addr
    focus = Focus(target, tuple(anchors.values()), current.turn, current.day)
    return bank.answer(current, focus, budget=budget)

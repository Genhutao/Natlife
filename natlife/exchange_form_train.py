"""Training labels for focus-dependent teaching, examples, disclosures and recovery."""

from .form_balance import train
from .form_train import lesson as previous
from .meaning import CONCEPTS, DIRECTION, EXTRA, ExchangeForm


def lesson(q, form, last, interest, gap, role, concept):
    if form in ("exit", "casting", "quoted") or concept:
        return previous(q, form, last, interest, gap, role, concept)
    if gap > 3:
        last = "pass"
    if q in EXTRA:
        if q in DIRECTION and form == "short":
            return ("short_no" if q == "instant_learning" else "short_yes"), "replace", "other"
        if q == "recovery":
            return ("recovery_ack" if last == "recovery" else "recovery"), "replace", "relieved"
        return q, "replace", "other"
    if last in EXTRA:
        if q in ("pass", "reason", "brief", "repeat", "rephrase", "example", "clarify"):
            op = {
                "why": "reason",
                "short": "brief",
                "continue": "repeat",
                "demonstrate": "example",
                "explain": "clarify",
                "challenge": "clarify",
                "rewrite": "rephrase",
            }.get(form, q)
            if op != "pass":
                style = last
                if last in DIRECTION:
                    if op == "brief":
                        style = "short_no" if last == "instant_learning" else "short_yes"
                    elif op == "example":
                        style = "teach_scope" if last == "teach_me" else "learn_demo"
                    elif op in ("reason", "clarify"):
                        style = "teach_scope" if last == "teach_me" else "learn_scope"
                elif last in CONCEPTS and op in ("example", "reason", "clarify"):
                    style = "example_" + last
                elif last in ("pace", "pace_reason"):
                    style = "explain_pace"
                elif last == "recovery":
                    style = "recovery_ack"
                return style, "retain", "other"
        last = "pass"
    return previous(q, form, last, interest, gap, role, concept)


if __name__ == "__main__":
    train(
        15100,
        policy=ExchangeForm,
        rule=lesson,
        name="n1_exchange_form",
        seed=827592,
        source=__file__,
        parent=None,
    )

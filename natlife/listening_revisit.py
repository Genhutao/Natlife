"""Revisit the latest attended outcome without copying or re-parsing the story."""

from dataclasses import replace

from .listening import DEPTH, Reply
from .listening_edits import Episode


def remember(state, choice, turn):
    return Episode(state.day, state.rows, state.answered or turn, choice)


def update(c, state, scope, day, variant, tape, raw):
    """Only after an actual reply. The timing model still grants the floor."""
    if not isinstance(state, Episode) or not state.answer or not state.answered:
        return None
    model = c.system.listening
    predict = getattr(model.reader, "edits", None)
    if not predict or scope.kind not in ("interaction", "assertion"):
        return None
    now = day.toordinal()
    turn = c.turn + 1
    previous = state.answer
    if (
        state.day != now
        or not 0 < turn - state.answered <= 2
        or not 0 < turn - previous.selected[1] <= DEPTH
    ):
        return None
    edit = predict([scope.text], [previous.event])[0]
    if edit.move == "pass" or edit.strength < 0.85:
        return None
    decision, _ = c._hear_floor(scope.text)
    cue, action, _ = decision
    if action not in ("pass", "single", "resume") or cue in ("hold", "mute"):
        return None
    report = dict(event="listening_edit", move=edit.move, confidence=edit.strength, committed=False)
    style = c.sequence if variant is None else variant
    if edit.move == "cancel":
        plan = [("status", "cancel")]
        refs = (turn,)
        report.update(event="listening_cancel")
        next_state = None
    elif edit.move == "clarify":
        plan = [("edit", "clarify")]
        refs = (previous.selected[1], turn)
        # The previous interpretation is disputed. Keep it as the object of
        # a possible correction, but don't silently reassert it on a recap.
        next_state = replace(state, answer=replace(previous, request="disputed"), answered=turn)
    elif edit.move == "correct":
        plan = [("edit", "correct"), ("minimal", edit.event)]
        refs = (previous.selected[1], turn)
        report.update(outcome=edit.event, revised=previous.selected[1], positions=[0, turn, 0])
        earlier = previous.selected[0]
        if earlier and turn - earlier <= DEPTH:
            effort, duration = previous.effort, previous.duration
        else:
            earlier, effort, duration = 0, "", ""
        # The forward-facing answer only cites the new outcome and retained
        # investment. The old outcome appears solely as the revision target.
        choice = Reply(
            edit.event,
            "correct",
            effort,
            "",
            duration,
            tuple(n for n in (earlier, turn) if n),
            edit.strength,
            (earlier, turn, 0),
        )
        rows = tuple((i, x) for i, x in state.rows if i == earlier)
        next_state = Episode(now, rows, turn, choice)
    elif edit.move == "recap":
        if previous.request == "disputed":
            plan = [("edit", "clarify")]
            refs = (previous.selected[1], turn)
            report.update(move="clarify")
            next_state = state
        else:
            plan = []
            refs = (previous.selected[1],)
            if previous.effort and turn - previous.selected[0] <= DEPTH:
                key = previous.effort
                if previous.duration:
                    key = {"wait": "delay", "effort": "time"}[key]
                plan.append(("opening", key))
                refs = (previous.selected[0], *refs)
            plan.append(("minimal", previous.event))
            report.update(
                outcome=previous.event, positions=[refs[0] if len(refs) > 1 else 0, refs[-1], 0]
            )
            next_state = state
    else:
        return None
    copy = previous.duration if plan[0][0] == "opening" else ""
    value = model.voice.render(plan, style, copy)
    if not value:
        return None
    result = c._operate(day, value, "listening", report, refs, "", variant)
    c.floor_cue, c.floor_action, c.floor_state = decision
    result.update(floor=action, timing_cue=cue, track="affect", intention="listen")
    c.listening_state = next_state
    if c.tape is not None:
        c.tape = tape.record(raw, value, now, turn)
    return result

"""Attach the learned listening state at the existing scoped conversation boundary.

The floor controller still grants the speaking turn. Historical dialogue text
is never replayed into the reader. A compressed clue is local to one branch
and has no write path to durable facts, profiles, or the online adapter.
"""

from .listening import ASK, DEPTH, Trace
from .listening_revisit import remember, update

HOLD = ("quiet", "defer", "listen")


def opening(c, scope):
    if (
        scope.kind != "interaction"
        or c.active_role != "none"
        or c.floor_action not in ("pass", "single", "resume")
        or c.suspended is not None
        or c.delayed is not None
        or getattr(c.tape, "mode", None)
    ):
        return False
    propose = getattr(c.system.listening.reader, "suggest", None)
    if propose is None:
        return False
    choice = propose(c, scope.text)
    return choice is not None and choice[0] == "hold" and choice[1] in HOLD


def before(c, scope, raw, day, variant, tape):
    """Return a fresh proposal only for an addressed turn in an open episode."""
    state = getattr(c, "listening_state", None)
    now = day.toordinal()
    turn = c.turn + 1
    if (
        c.active_role != "none"
        or not state
        or state.day != now
        or (state.answered and turn - state.answered > 2)
    ):
        c.listening_state = None
        return None
    if not state.answered and c.floor_action not in HOLD:
        c.listening_state = None
        return None
    if scope.kind == "material" or not scope.text or len(scope.text) > 94:
        return None
    model = c.system.listening
    if state.answered:
        changed = update(c, state, scope, day, variant, tape, raw)
        if changed is not None:
            return changed
        if getattr(getattr(state, "answer", None), "request", None) == "disputed":
            c.listening_state = None
            return None
    obs = model.reader.read([scope.text])[0]
    quoted = any(s.kind == "report" for s in scope.spans)
    cancelled = not quoted and obs.mode == "cancel" and max(obs.prob) >= 0.80
    request = not quoted and obs.mode in ASK and max(obs.prob) >= 0.65
    # If the user actually revoked the account, never deliver the old
    # deferred response. The revocation itself is the sole remaining source.
    released = (
        not state.answered
        and request
        and len(state.rows) == 1
        and state.rows[0][1].mode == "cancel"
        and 0 < turn - state.rows[0][0] <= DEPTH
    )
    if (cancelled and state.answered) or released:
        source = state.rows[0][0] if released else turn
        score = min(max(obs.prob), max(state.rows[0][1].prob)) if released else max(obs.prob)
        decision, _ = c._hear_floor(scope.text)
        cue, action, _ = decision
        if action in ("pass", "resume", "single") and (
            state.answered or cue in ("release", "interrupt")
        ):
            value = model.voice.render(
                [("status", "cancel")], c.sequence if variant is None else variant
            )
            if value:
                result = c._operate(
                    day,
                    value,
                    "listening",
                    dict(event="listening_cancel", confidence=score, committed=False),
                    (source,),
                    "",
                    variant,
                )
                c.floor_cue, c.floor_action, c.floor_state = decision
                result.update(floor=action, timing_cue=cue, track="focus", intention="listen")
                c.listening_state = None
                if c.tape is not None:
                    c.tape = tape.record(raw, value, now, turn)
                return result
    if request and not released:
        choice = model.decide(state, obs, turn, now)
        if choice:
            decision, _ = c._hear_floor(scope.text)
            cue, action, hidden = decision
            if action in ("pass", "resume", "single") and (
                state.answered or cue in ("release", "interrupt")
            ):
                value = model.voice.say(choice, c.sequence if variant is None else variant)
                if value:
                    result = c._operate(
                        day, value, "listening", choice.report(), choice.refs, "", variant
                    )
                    c.floor_cue, c.floor_action, c.floor_state = decision
                    result.update(floor=action, timing_cue=cue, track="affect", intention="listen")
                    if action == "resume":
                        result["resumed"] = choice.selected[1]
                    c.listening_state = remember(state, choice, turn)
                    if c.tape is not None:
                        c.tape = tape.record(raw, value, now, turn)
                    return result
    if not quoted and obs.mode in ("cancel", "shift") and max(obs.prob) >= 0.80:
        # Retire the temporary episode. No other topic may inherit its
        # investment, even if a new outcome appears before the next reply.
        c.listening_state = Trace(now).add(now, turn, obs) if cancelled else Trace(now)
    elif state.answered:
        c.listening_state = None
    elif not quoted or obs.mode not in ("cancel", "hold", "shift", *ASK):
        # Reports may carry an observation of an event; an embedded speech
        # command never changes our own turn-taking or invalidates a source.
        c.listening_state = state.add(now, turn, obs)
    return None


def after(c, day, scope, copy, result):
    """Open on a real hold, retire on role changes or a completed unrelated task."""
    if result.get("style") == "listening":
        return
    state = getattr(c, "listening_state", None)
    now = day.toordinal()
    if (
        state
        and state.answered
        and state.day == now
        and 0 < c.turn - state.answered < 2
        and c.active_role == "none"
        and c.floor_action not in HOLD
        and (copy is not None or scope.kind == "material")
    ):
        # A brief quotation or translation is not a correction. Keep the
        # same concept and its original expiry for a possible return.
        return
    if c.active_role != "none" or c.floor_action not in HOLD:
        c.listening_state = None
        return
    if state is None or state.day != now or state.answered:
        c.listening_state = Trace(now)
    if copy is not None or scope.kind == "material":
        return
    result["listening_clues"] = len(c.listening_state.rows)

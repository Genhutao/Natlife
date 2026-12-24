"""Ground a retrospective question in the last witnessed proposal, never in answer text."""


def speech_record(c, act, day, variant, now):
    from .occasion_dialogue import Recall

    latest = getattr(c, "request_record", None)
    initial = act in ("initial_request", "initial_done")
    record = latest.initial if latest and initial and latest.initial else latest
    if (
        not record
        or record.day != day
        or record.role != c.active_role
        or not 0 <= now - record.time < 600
        or not 0 <= c.turn - record.turn < 6
    ):
        # The question can be clear even when the episode has expired. Use
        # the same missing-evidence receipt as an explicit temporal query.
        if act == "prior_formula" and getattr(getattr(c, "system", None), "moment", None) is not None:
            from .moment import Question
            from .moment_session import resolve

            return resolve(c, c.system.moment_voice, Question("latest", "formula", 0), day, variant, now)
        return
    if act == "inverse_request":
        angle = "request_inverse"
    elif act in ("prior_formula", "request_owner"):
        angle = act
    elif act in ("prior_request", "initial_request"):
        angle = {
            "describe": "request_meaning",
            "interpret": "request_meaning",
            "offer": "request_offer",
            "permission": "request_optional",
            "no_result": "request_hold",
            "silent": "request_hold",
        }.get(record.instruction, "request_positive")
    elif act in ("prior_done", "initial_done"):
        if record.result is not None:
            angle = "choice_done"
        else:
            angle = {
                "tease": "choice_play",
                "decline": "choice_declined",
                "offer": "choice_offer",
                "unverified": "choice_failed",
                "zero": "choice_failed",
            }.get(record.decision, "choice_hold")
    else:
        return
    if act == "initial_done" and angle in (
        "choice_play",
        "choice_hold",
        "choice_declined",
        "choice_offer",
    ):
        angle = "initial_" + angle.removeprefix("choice_")
    if act == "prior_formula":
        if not record.program:
            return
        line = c.system.tasks.voice.express(
            c.active_role, "describe", variant, E=record.program.display(), K=record.program.kind
        )
    else:
        line = c.system.joint_voice.say(angle, variant, c.active_role)
    if not line:
        return
    t = c.turn + 1
    refs = tuple(dict.fromkeys([*record.refs, record.turn, t]))
    op = dict(
        event="conversation",
        intent=act,
        angle=angle,
        anchor=act,
        origin=record.turn,
        discussed=latest.turn,
        topics=("request",),
        invited=False,
        executed=False,
        bound=True,
        source_decision=record.decision,
        source_intent=record.instruction,
        source_executed=record.result is not None or record.decision in ("unverified", "zero"),
        source_verified=record.result is not None,
    )
    return Recall(line, refs, op)

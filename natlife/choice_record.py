"""Ground a retrospective question in the last witnessed proposal, never in answer text."""


def speech_record(c, act, day, variant, now):
    from .occasion_dialogue import Recall

    record = getattr(c, "request_record", None)
    if (
        not record
        or record.day != day
        or record.role != c.active_role
        or not 0 <= now - record.time < 600
        or not 0 <= c.turn - record.turn < 6
    ):
        return
    if act == "inverse_request":
        angle = "request_inverse"
    elif act == "prior_request":
        angle = {
            "describe": "request_meaning",
            "interpret": "request_meaning",
            "offer": "request_offer",
            "permission": "request_optional",
            "no_result": "request_hold",
            "silent": "request_hold",
        }.get(record.instruction, "request_positive")
    elif act == "prior_done":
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
        discussed=record.turn,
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

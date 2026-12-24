"""Use small, time-limited semantic witnesses rather than repeating a transcript.

Query paths can inspect the accepted proposals and performances, but cannot
run the arithmetic machine, modify a user's name, or mint a second witness.
"""

from fractions import Fraction

from .action_follow import recent
from .joint_session import available
from .request_program import show
from .timeline import decode
from .word_use_session import Proposal


def perform(c, text, day, variant, now, voice, *, request=None):
    from .role_goal_plan import VARIANTS

    sound, refs, root = voice
    flow = c.live_flow
    expressions = sorted(
        (
            a
            for a in recent(flow, day, c.turn, now)
            if a.kind == "math" and a.role == c.active_role and a.operand
        ),
        key=lambda a: a.turn,
    )
    cues = available(flow, day, c.turn, c.active_role, now)
    sounds = [row for row in cues if row.sound and not row.revoked]
    # Property and object have independent ages. A query is not a new
    # performance. Only its previous focus can be carried to another query.
    last_query = cues[-1] if cues and cues[-1].turn == c.turn and not getattr(flow, "sends", 0) else None
    reader = getattr(c.system, "episode_axis", None)
    focus = last_query.axis if last_query else ""
    if not focus and last_query and last_query.sound:
        focus = "sound"
    inherited = None
    if request is None and reader and focus and sounds:
        inherited = reader.query(text, focus)
    q = request or inherited or c.system.episode.read(text, bool(sound), bool(expressions))
    if not q:
        return
    turn = c.turn + 1
    who = c.system.episode_voice
    say = lambda key, *args: who.line(key, variant, *args)
    conf = round(q.confidence, 6)
    if q.op == "again":
        if not sound or q.number == "none":
            return
        line = c.system.imitation_voice.spell((q.number, sound, VARIANTS[variant % len(VARIANTS)]))
        if line:
            return Proposal(
                line,
                tuple(dict.fromkeys((*refs, turn))),
                dict(
                    event="imitation",
                    intent=q.number,
                    sound=sound,
                    origin=root or turn,
                    linked=bool(root),
                    performed=True,
                    contextual=True,
                    confidence=conf,
                ),
            )
        return

    def answer(line, sources=(), **data):
        if line:
            context = (last_query.turn,) if inherited else ()
            refs = tuple(dict.fromkeys((*sources, *context, turn)))
            return Proposal(
                line,
                refs,
                dict(
                    event="word_use",
                    intent="episode",
                    anchor="moment",
                    field=q.op,
                    when=q.time,
                    confidence=conf,
                    inherited=bool(inherited),
                    executed=False,
                    evidence=list(refs[:-1]),
                    **data,
                ),
            )

    if q.op in ("same_sound", "same_count", "heard", "how_many"):
        if not sounds:
            return answer(say("missing"), supported=False)
        paired = q.op in ("same_sound", "same_count")
        if paired and len(sounds) < 2:
            return answer(say("single"), (sounds[-1].turn,), supported=False)
        if q.time in ("before", "second") and len(sounds) < 2:
            return answer(say("missing"), supported=False)
        position = {"first": 0, "second": 1, "before": -2, "latest": -1}
        selected = sounds[-2:] if paired else [sounds[position[q.time]]]
        # A prior response asking for clarification or a role announcement
        # has no count and cannot serve as proof of a number of calls.
        if q.op in ("same_count", "how_many"):
            if any(not row.vocal_count for row in selected):
                return answer(say("missing"), supported=False)
            values = [row.vocal_count for row in selected]
        else:
            values = [row.sound for row in selected]
        forms = [say(x) for x in values]
        ids = tuple(row.turn for row in selected)
        if paired:
            equal = values[0] == values[1]
            line = say("same", forms[0]) if equal else say("different", *forms)
            return answer(line, ids, supported=True, equal=equal)
        if q.time in ("first", "second") and c.turn > 14:
            # The beginning may have fallen out of this window. Do not
            # present the oldest surviving entry as the user's first request.
            return answer(say("missing"), supported=False)
        return answer(
            forms[0]
            if q.time in ("second", "before")
            else say(q.time if q.time == "first" or q.op == "heard" else "how_many", forms[0]),
            ids,
            supported=True,
        )
    if not expressions:
        return
    last = expressions[-1]
    if q.op == "withhold":
        # A new constraint on an expression. The task history stays intact.
        # No statement that an earlier answer has been undone.
        return answer(say("withhold"), (last.turn,), supported=True)
    if q.op == "operands":
        ref = (last.turn,)
        record = getattr(c, "request_record", None)
        expr = decode(last.operand)
        if (
            record
            and record.day == day
            and record.role == c.active_role
            and 0 <= c.turn - record.turn < 7
            and 0 <= now - record.time < 600
            and last.turn in (record.turn, *record.refs)
            and record.program.display() == expr
        ):
            parts = record.program.surface
            if len(parts) == 3 and isinstance(parts[0], Fraction) and isinstance(parts[2], Fraction):
                return answer(say("number_pair", show(parts[0]), show(parts[2])), ref, supported=True)
        return answer(say("single_number", expr), ref, supported=True)
    if q.op not in ("prior_task", "tasks"):
        return
    if len(expressions) == 1:
        return answer(say("unknown_task", decode(last.operand)), (last.turn,), supported=False)
    earlier = expressions[-2]
    expr = decode(earlier.operand)
    line = say("tasks", expr, decode(last.operand)) if q.op == "tasks" else say("prior_task", expr)
    return answer(line, (earlier.turn, last.turn), supported=True)


def describe(op, checks):
    field = op["field"]
    if op.get("inherited"):
        checks.append("沿用了上一轮关注的内容，核对的是原先发生过的动作。")
    if field in ("operands", "prior_task", "tasks", "withhold"):
        checks.append("本轮只读之前的提问，没有执行计算。")
    if not op["supported"]:
        return "当前有效的记录不足以回答这次追问。"
    if field == "withhold":
        return "你希望先不说计算结果。"
    if field == "operands":
        return "你在问刚才的算式里有哪些数。"
    if field == "prior_task":
        return "对照最近两次提问，找前一道题。"
    if field == "tasks":
        return "按先后顺序核对了两道题。"
    if field in ("same_sound", "same_count"):
        return "对比了前两次实际模仿的" + ("叫声。" if field == "same_sound" else "次数。")
    return "核对了实际模仿的" + ("次数。" if field == "how_many" else "叫声。")

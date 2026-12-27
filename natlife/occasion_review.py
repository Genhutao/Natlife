"""Resume a partially visited question on the ordinary attention stream.

A continuation has no access to live chat text or the socket. A verified
result can be offered to the same learned idle policy that handles other
recollections. It never writes training evidence, even when it speaks.
"""

from dataclasses import dataclass, replace

from .occasion_dialogue import NAMES, present
from .occasion_walk import walk


@dataclass(frozen=True, eq=False)
class Review:
    origin: object
    cursor: object
    finding: object = None
    ticks: int = 0

    @property
    def complete(self):
        return self.cursor is None

    def current(self, c, day):
        return (
            c.turn == self.origin.turn
            and day.toordinal() == self.origin.day
            and getattr(c, "diary", None) is self.origin
            and c.active_role == "none"
            and c.simulation is None
            and c.floor_action == "pass"
            and c.open
        )


def task(c, day, out, previous):
    diary = getattr(c, "diary", None)
    if not diary or not diary.pending or not diary.focus or diary.turn != c.turn or diary.day != day:
        return None
    if previous and previous.origin is diary and out.get("tick"):
        return previous
    if out.get("style") == "occasion" and (out.get("operation") or {}).get("event") == "budget":
        return Review(diary, diary.pending)
    return None


def inspect(item, frame, system, level):
    job = frame.episode
    state = job.origin
    steps = {"deep": 3, "normal": 2, "low": 1}[level]
    resume = getattr(system.occasions, "resume_walk", walk)
    out, cursor = resume(system.occasions, state, state.focus, cursor=job.cursor, batch=3, budget=steps)
    if cursor and cursor.count >= 15:
        cursor = None
    update = replace(job, cursor=cursor, finding=out if cursor is None else None)
    probes = out.probes[job.cursor.count :]
    # Include only the most recent work and actual source numbers in the public summary.
    labels = "、".join(dict.fromkeys(NAMES[x] for x in probes))
    count = sum(out.visits[job.cursor.count :])
    reason = f"沿着{labels}核对了 {count} 条新记录。" if labels else "这次没有新的可查入口。"
    if labels and probes[0] != job.cursor.probes[-1]:
        reason = f"从{NAMES[job.cursor.probes[-1]]}换到{labels}，核对了 {count} 条新记录。"
    if out.status == "answer":
        reason += "有一条经历符合全部条件。"
    elif out.status == "ambiguous":
        reason += "仍有几次经历符合，暂时无法区分。"
    elif cursor is None:
        reason += "目前没有足够依据确认。"
    details = dict(
        step=item.step,
        confirmed=out.status == "answer",
        status=out.status,
        entries=probes,
        visits=count,
        discovered=out.discovered,
        directions=len(set(out.probes)),
        complete=cursor is None,
    )
    extras = (replace(item, step=item.step + 1),) if cursor else ()
    return replace(frame, episode=update), (reason, (item.turn, *out.sources), extras, details)


def attach(job, c, day, auto):
    if not (job.complete and job.current(c, day)):
        return False
    if auto and job.finding.status == "answer" and job.finding.sources:
        c.occasion_ready = job
        return True
    cancel(c)
    return False


def cancel(c):
    c.occasion_ready = None
    diary = getattr(c, "diary", None)
    if diary is not None and diary.pending is not None:
        c.diary = replace(diary, pending=None)
        c.open = False


def follow(c, day, out):
    """Called only on the single idle writer, after the normal foreground and
    device decisions. A correction, new speaker, quiet turn or moved time wins.
    """
    job = c.occasion_ready
    if not job.current(c, day) or out.get("text") or out.get("device"):
        cancel(c)
        return out
    fact = job.finding
    state = job.origin
    # Recheck the cited event and active focus. No row was added by remembering.
    valid = (
        fact.status == "answer"
        and state.focus.target == fact.field
        and any(r.turn == fact.episode for r in state.rows)
        and all(0 < i < c.turn for i in fact.sources)
    )
    action, score = c.system.learning.policy.consider(
        fact.trust, len(fact.sources), 0, job.ticks, True, valid, False, c.open
    )
    out.update(continuation=action, continuation_confidence=round(score, 4))
    if valid and action == "consider" and job.ticks < 2:
        c.occasion_ready = replace(job, ticks=job.ticks + 1)
        out.update(pending_focus=True, activity="think", pace="soon")
        return out
    cancel(c)
    if not valid or action != "report":
        return out
    c.diary = replace(c.diary, focus=replace(state.focus, episode=fact.episode))
    utterance = present(c.system.occasions, c.diary, fact)
    out.update(
        text="想起来了，" + utterance.text,
        style="occasion",
        operation=utterance.report(),
        channel="speak",
        activity="act",
        pace="rest",
        voluntary=True,
        outgoing=True,
        ended=True,
        sources=list(utterance.sources),
        source=utterance.sources[0],
        linked=True,
        track="episode",
        intention="occasion",
        match=fact.trust,
        confidence=fact.trust,
        delivery=score,
        pending_focus=False,
    )
    return out

"""Resolve learned time and topic keys against independent witnessed facts.

The first accepted revision and the last execution are distinct events.
No method here accepts a calculator, history text, message archive or prompt.
"""

from dataclasses import dataclass, replace

from .joint_session import available
from .occasion_dialogue import Recall
from .request_program import show


@dataclass(frozen=True)
class Slice:
    """A bounded view of versions of one proposal or runs of one reported feeling."""

    cells: tuple
    lost_start: bool = False
    include_middle: bool = False

    def pick(self, when):
        if not self.cells:
            return ()
        if when == "previous":
            return self.cells[-2:-1]
        if when == "latest":
            return self.cells[-1:]
        if self.lost_start:
            return ()
        if when == "first" or len(self.cells) == 1:
            return self.cells[:1]
        if when == "compare":
            if self.include_middle:
                return self.cells
            return self.cells[0], self.cells[-1]
        return ()


def usable(record, day, role, turn, now):
    return (
        record.day == day
        and record.role == role
        and 0 < turn - record.turn <= 6
        and 0 <= now - record.time < 600
    )


def versions(record, day, role, turn, now):
    if not record or not usable(record, day, role, turn, now):
        return Slice(())
    rows = tuple(x for x in record.versions if usable(x, day, role, turn, now))
    return Slice((*rows, record), record.truncated or len(rows) != len(record.versions))


def snapshots(previous, day, role, turn, now, *, revision):
    """Bound storage to one level. Re-execution replaces the same version."""
    series = versions(previous, day, role, turn, now)
    if not series.cells:
        return (), False
    if not revision:
        return series.cells[:-1], series.lost_start
    # Do not keep an execution's earlier request or its family recursively.
    return (
        *series.cells[:-1],
        replace(previous, initial=None, versions=(), truncated=False),
    ), series.lost_start


def feelings(rows, turn, now):
    """Consolidate consecutive same-direction statements, split on polarity changes.

    A query does not renew an event and a withdrawal invalidates all older
    testimony. Do not use role-play, hypotheticals or reports as personal votes.
    """
    groups = []
    lost = False
    for item in reversed(rows):
        if item.revoked:
            break
        if (
            len(item.relation) != 4
            or item.relation[:2] != ("user", "user")
            or item.relation[-1] != "said"
        ):
            continue
        if not 0 < turn - item.turn <= 6 or not 0 <= now - item.created < 240:
            lost = True
            break
        if not groups or groups[-1][0].relation[2] != item.relation[2]:
            groups.append([])
        groups[-1].append(item)
    return Slice(tuple(tuple(reversed(g)) for g in reversed(groups)), lost, include_middle=True)


def report_feeling(picks, when):
    if not picks:
        return "uncertain", (), ()
    sources = tuple(row.turn for group in picks for row in group)
    if when == "compare":
        if len(picks) >= 3:
            # Reversals can share endpoints with a completely stable history.
            # Preserve every intervening group, including all its witnesses.
            movement = "return" if len(picks) == 3 else "vary"
            end = "kind" if picks[-1][-1].relation[2] == "warm" else "hurt"
            act = movement + "_" + end
        elif len(picks) == 2:
            act = "uplift" if picks[-1][-1].relation[2] == "warm" else "down"
            if picks[0][-1].relation[2] == picks[1][-1].relation[2]:
                act = "stable_kind" if picks[0][-1].relation[2] == "warm" else "stable_hurt"
        elif len(sources) == 1:
            act = "paired"
        else:
            act = "stable_kind" if picks[0][-1].relation[2] == "warm" else "stable_hurt"
    else:
        act = "kind" if picks[-1][-1].relation[2] == "warm" else "hurt"
    return act, (), sources


def report_task(picks, when, field):
    if not picks or not all(x.program for x in picks):
        return "unknown", (), ()
    first, last = picks[0], picks[-1]
    cues = tuple(dict.fromkeys(t for row in picks for t in (*row.refs, row.turn)))
    if when != "compare":
        if field == "formula":
            return "formula", (last.program.display(),), cues
        if last.result is not None:
            return "value", (show(last.result),), cues
        act = "failed" if last.decision in ("zero", "unverified") else "held"
        return act, (last.program.display(),), cues
    if len(picks) == 1:
        return "again", (first.program.display(),), cues
    if field == "formula":
        return "change", (first.program.display(), last.program.display()), cues
    status = first.result is not None, last.result is not None
    act = {
        (True, True): "both",
        (True, False): "waiting",
        (False, True): "wait_first",
        (False, False): "neither",
    }[status]
    return (
        act,
        tuple(show(r.result) if r.result is not None else r.program.display() for r in picks),
        cues,
    )


def recall(c, reader, voice, text, day, variant, now):
    key = reader.read(text)
    if not key:
        return
    return resolve(c, voice, key, day, variant, now)


def resolve(c, voice, key, day, variant, now):
    role = c.active_role
    rows = available(c.live_flow, day, c.turn, role, now)
    field = key.field
    bridge = None
    if field == "follow":
        if (
            not rows
            or rows[-1].turn != c.turn
            or getattr(c.live_flow, "sends", 0)
            or not 0 <= now - rows[-1].created < 180
        ):
            return
        last = rows[-1]
        if last.moment:
            field = last.moment
        elif (
            last.topic == "request"
            and c.request_record
            and c.request_record.turn == last.turn
            and c.request_record.versions
        ):
            # With no explicit field the object being edited is the proposal,
            # never the unobserved value of a postponed calculation.
            field = "formula"
        elif last.relation and last.relation[:2] == ("user", "user") and last.relation[-1] == "said":
            field = "regard"
        else:
            return
        bridge = last.turn
    personal = field == "regard"
    turn = c.turn + 1
    if personal:
        timeline = feelings(rows, turn, now)
        picks = timeline.pick(key.when)
        act, values, cues = report_feeling(picks, key.when)
        roots = tuple(g[0].turn for g in picks)
    else:
        timeline = versions(c.request_record, day, role, turn, now)
        picks = timeline.pick(key.when)
        act, values, cues = report_task(picks, key.when, field)
        roots = tuple(row.turn for row in picks)
    line = voice.say(key.when, act, role, variant, *values)
    if not line:
        return
    actor = c._origin("actor") if role != "none" else None
    refs = tuple(dict.fromkeys(i for i in (*cues, bridge, actor, turn) if i))
    topic = "affection" if personal else "request"
    op = dict(
        event="conversation",
        intent="moment",
        field=field,
        when=key.when,
        angle=act,
        anchor="moment",
        origin=roots[-1] if roots else 0,
        discussed=timeline.cells[-1].turn if not personal and timeline.cells and roots else 0,
        confidence=round(key.confidence, 6),
        bound=bool(roots),
        topics=(topic,),
        invited=False,
        executed=False,
        selected=roots,
        evidence=cues,
        context_turn=bridge,
        verified=tuple(row.result is not None for row in picks) if not personal else (),
    )
    return Recall(line, refs, op)


def describe(op, checks):
    field = dict(formula="题目", value="计算结果", regard="你谈到的自我感受")[op["field"]]
    when = dict(first="最初", previous="上一次", latest="最近一次", compare="前后")[op["when"]]
    if op.get("context_turn"):
        checks.append(f"沿用了第{op['context_turn']}轮的提问对象。")
    if not op["selected"]:
        return f"我在回想{when}的{field}，还没有找到能确认的依据。"
    refs = "、".join(map(str, op["selected"]))
    checks.append(f"查到的记录来自第{refs}轮。")
    if op["field"] == "regard":
        checks.append("只参考你当时说过的感受，不能断定你现在仍然这样想。")
    else:
        checks.append("本轮只回看当时的记录，没有执行运算。")
        if op["field"] == "value" and not all(op["verified"]):
            checks.append("其中有题目未得到经过核实的结果。")
    return f"你想核对{when}的{field}。"

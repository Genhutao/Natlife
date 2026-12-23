"""Perform one selected attention operation and publish its checkable result.

No private samples, messages or unspoken draft strings are published or
stored. Only immutable facts from the current branch may enter a link.
"""

from dataclasses import replace
from math import exp

import torch

from .affective_bridge import NAMES
from .impulse import MOTIVES
from .impulse_session import LABELS, Flow, compose, step

SUBJECTS = ("person", "place", "food", "activity")


def neighbors(bank, diary, row):
    """Look up bounded alternatives by exact identity, never by calendar alone."""
    choices = []
    for kind in SUBJECTS:
        cue = row.get(kind)
        if cue is None:
            continue
        candidates = [
            diary.rows[i] for i in diary.postings.get(cue.address, ())[-7:] if diary.rows[i] is not row
        ]
        retention = bank.retained(candidates, diary.day, diary.turn)
        for other, p in zip(candidates, retention, strict=True):
            match = other.get(kind)
            if p < 0.16 or not match or float(match.key @ cue.key) <= 0.975:
                continue
            for name in ("food", "activity", "place", "person"):
                left = other.get(name)
                right = row.get(name)
                if (
                    left
                    and right
                    and left.address != right.address
                    and float(left.key @ right.key) < 0.975
                ):
                    quality = p * other.reliability * (0.75 + 0.25 * other.impact)
                    choices.append((quality, (cue, match, left, right)))
                    break
    return max(choices, key=lambda x: x[0], default=(0.0, ()))[1]


def evidence(cells):
    return sorted({turn for c in cells for turn in c.witnesses})


def compare(system, f, action):
    """Change only the tested variable, using the same model and starting state."""
    ctx = f.context
    if action == "duration":
        short = step(system.impulse, f, f.last)
        long = step(system.impulse, f, f.last + 30.0)
        a, b = short.state[-1], long.state[-1]
        return (
            f"按当前状态估算，如果再安静半分钟，开口意愿会从 {a:.0%} 变到 {b:.0%}。",
            dict(before=a, projected=b, horizon=30),
        )
    if action == "delivery":
        plain = replace(f, sends=0)
        actual = step(system.impulse, f, f.last + 30.0)
        alternate = step(system.impulse, plain, f.last + 30.0)
        a, b = actual.state[-1], alternate.state[-1]
        return (
            f"已经主动说了 {f.sends} 次。只改变已发次数，半分钟后的开口意愿估计相差 {abs(a - b):.0%}。",
            dict(projected=a, without_sends=b, horizon=30),
        )
    i = max(range(len(MOTIVES)), key=lambda z: f.state[z])
    neutral = replace(
        ctx, signals=tuple(0.0 if k == i else value for k, value in enumerate(ctx.signals))
    )
    start = replace(Flow.start(f.heard), state=f.prior)
    a = step(system.impulse, replace(start, context=ctx), f.heard, writing=True).state[i]
    b = step(system.impulse, replace(start, context=neutral), f.heard, writing=True).state[i]
    cause = NAMES.get(ctx.mood) if i < 2 else None
    if ctx.topic is not None and i == 3:
        cause = system.occasions.decode(ctx.topic)
    source = "「" + cause + "」" if cause else "这次对话的主要"
    return (
        f"回看刚才的回应，去掉{source}线索时，{LABELS[i]}强度从 {a:.0%} 变到 {b:.0%}。",
        dict(motive=MOTIVES[i], with_cue=a, without_cue=b),
    )


@torch.inference_mode()
def review(system, f):
    ctx = f.context
    if not ctx.turn or not ctx.refs or not system.resonance:
        return None
    i = max(range(len(MOTIVES)), key=lambda z: f.state[z])
    fields = (
        True,
        ctx.row is not None,
        bool(ctx.adjacent),
        ctx.mood != "neutral",
        f.sends > 0,
        1 - exp(-max(0.0, f.last - f.heard) / 85.0),
        f.state[i],
        f.state[-1],
        bool(f.spoken),
    )
    action, belief = system.resonance.pick(fields, f.reviewed)
    if action == "wander" or action in f.reviewed:
        return None
    refs = list(ctx.refs)
    extra = {}
    if action == "bridge" and ctx.adjacent:
        cue, match, earlier, current = ctx.adjacent
        active, then, now = map(system.occasions.decode, (cue, earlier, current))
        refs = evidence(ctx.adjacent)
        summary = f"两段记录都提到了「{active}」。前一段关联「{then}」，这一段关联「{now}」。"
        title = "共同线索"
        extra = dict(shared=cue.field, contrast=earlier.field)
    elif action == "episode" and ctx.row is not None:
        cells = [
            ctx.row.get(k)
            for k in ("person", "place", "activity", "food", "period", "weather")
            if ctx.row.get(k)
        ]
        if not cells:
            return None
        words = [system.occasions.decode(c) for c in cells]
        refs = evidence(cells)
        summary = "同一次经历里可以核对到" + "、".join(f"「{word}」" for word in words) + "。"
        title = "回看经历"
        extra = dict(fields=[c.field for c in cells])
    elif action == "response" and f.spoken:
        motive = MOTIVES[i]
        if motive == "curiosity" and ctx.topic is None:
            return None
        topic = system.occasions.decode(ctx.topic) if motive == "curiosity" else ""
        _, selected = compose(system, f, motive, topic)
        if selected < 0:
            summary = "这次想到的说法和刚才的意思太接近，暂时没有新的补充。"
        elif selected > 0:
            summary = "对照了刚才说过的话，另一个表达方向与之前的意思重合更少。"
        else:
            summary = "刚才的对话还有可以接着聊的地方，已核对过这次想表达的意思。"
        title = "对照上文"
        extra = dict(motive=motive, selected=selected, compared=len(f.spoken))
    elif action in ("motive", "duration") or (action == "delivery" and f.sends):
        summary, extra = compare(system, f, action)
        title = {"duration": "安静时间", "delivery": "发言反馈", "motive": "线索影响"}[action]
    else:
        return None
    return dict(
        kind="resonance",
        title=title,
        summary=summary,
        sources=refs,
        details=dict(action=action, score=round(belief, 4), **extra),
    )


def accept_review(f, event):
    details = event["details"]
    choice = details["action"]
    plan = f.plan
    if choice == "response":
        plan = (details["motive"], details["selected"])
    return replace(f, reviewed=(*f.reviewed, choice), plan=plan)

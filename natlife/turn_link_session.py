"""Volatile per-conversation addresses for speech, pace and self-reported preference."""

from dataclasses import dataclass

from .role_goal_plan import VARIANTS
from .turn_link import SLOT
from .word_use_session import Proposal


@dataclass(frozen=True)
class Trace:
    turn: int
    day: int
    at: float
    role: str
    kind: str
    value: tuple = ()

    def valid(self, day, turn, now, role):
        return (
            self.day == day
            and self.role == role
            and 0 <= turn - self.turn < 6
            and 0 <= now - self.at < 300
        )


def observe(prior, c, day, out, now):
    valid = tuple(t for t in prior if t.valid(day, c.turn, now, c.active_role))
    op = out.get("operation") or {}
    if out.get("tick") or op.get("intent") != "link" or out.get("corrected") or not out.get("ended"):
        return valid
    act = op["move"]
    if act in ("like", "change", "avoid", "erase"):
        keep = tuple(t for t in valid if t.kind not in ("liked", "avoided"))
        if act == "erase":
            return keep
        item = getattr(c, "witness", None)
        if not isinstance(item, tuple) or not item or not all(type(k) is int for k in item):
            return valid
        return (
            *keep,
            Trace(c.turn, day, now, c.active_role, "avoided" if act == "avoid" else "liked", item),
        )
    if act in ("joy", "loss", "close"):
        result = dict(joy="won", loss="miss", close="near")[act]
        keep = tuple(t for t in valid if t.kind not in ("won", "miss", "near"))
        return (*keep, Trace(c.turn, day, now, c.active_role, result))
    if act in ("faster", "slower"):
        keep = tuple(t for t in valid if t.kind not in ("quick", "gentle"))
        return (*keep, Trace(c.turn, day, now, c.active_role, "quick" if act == "faster" else "gentle"))
    return valid


def channels(flow, day, turn, now, role):
    if not flow or flow.context.turn != turn or flow.context.day != day:
        return ("none",) * 4, {}
    pointers = {t.kind: t for t in flow.links if t.valid(day, turn, now, role)}
    pace = next((k for k in pointers if k in ("quick", "gentle")), "none")
    taste = next((k for k in pointers if k in ("liked", "avoided")), "none")
    speech = "none"
    if flow.sends and flow.last_send and 0 <= now - flow.said < 150 and flow.context.role == role:
        speech = flow.delivered_tone
    result = next((k for k in pointers if k in ("won", "miss", "near")), "none")
    return (speech, pace, taste, result), pointers


def sent(out, role):
    if not out.get("ended") or out.get("corrected") or not out.get("text"):
        return "none"
    if role == "cat":
        return "cat"
    # Use only the channel of an actual delivery, never a pending thought.
    style = out.get("style")
    motive = (out.get("operation") or {}).get("motive")
    if style in ("warm_sad", "warm_lonely", "warm_anxious") or motive == "care":
        return "concern"
    if style in ("warm_happy", "warm_relieved") or motive == "delight":
        return "cheer"
    return "other"


def propose(c, text, day, variant, now):
    role = c.active_role
    if role not in ("none", "cat"):
        return
    state, ptr = channels(c.live_flow, day, c.turn, now, role)
    s, p, t, result = state
    learner = c.system.turn_link
    guess = learner.read(text, state)
    if not guess:
        return
    act, part, conf = guess
    refs = []
    origin = 0
    if act in ("comfort", "aside", "play", "surprise"):
        if s == "none":
            return
        refs.extend(c.live_flow.send_refs)
        origin = c.turn
    elif act in ("fast", "slow"):
        if p not in ptr:
            return
        origin = ptr[p].turn
    elif act == "celebrate":
        if result != "won":
            return
        origin = ptr[result].turn
    elif act in ("recall", "ask", "erase", "share"):
        if t not in ptr:
            return
        origin = ptr[t].turn
        if act != "erase":
            part = "".join(map(chr, ptr[t].value))
    if origin:
        refs.append(origin)
    if role == "cat":
        refs.append(c._origin("actor"))
    refs.append(c.turn + 1)
    if part and (not part.isalnum() or len(part) > 20):
        return
    output = learner.voice.spell((act, "cat" if role == "cat" else "plain", VARIANTS[variant % 3]))
    if not output or output.count(SLOT) != int(bool(part)):
        return
    op = dict(
        event="word_use",
        intent="link",
        move=act,
        angle=act,
        origin=origin,
        confidence=conf,
        delivered=s if act in ("comfort", "aside", "play", "surprise") else "none",
    )
    return Proposal(
        output.replace(SLOT, part),
        tuple(dict.fromkeys(x for x in refs if x)),
        op,
        witness=tuple(map(ord, part)) if act in ("like", "change", "avoid") else None,
    )


def describe(op, checks):
    if op["delivered"] != "none":
        checks.append("刚才确实发过补充消息，短追问也可能另有所指。")
        return "你可能是在问我刚刚补的那句。"
    if op["move"] in ("faster", "slower", "fast", "slow"):
        return "你在谈回复的快慢，我对照了刚才的要求。"
    if op["move"] in ("loss", "close"):
        return "你提到一次没有赢的经历，心情还要听你自己说。"
    if op["move"] == "missing":
        return "当前没有你亲口确认过的口味线索。"
    if op["move"] == "celebrate":
        return "你在问我为谁庆祝。"
    if op["move"] == "share":
        return "你在问我想不想尝刚才提到的东西。"
    if op["move"] == "joy":
        return "你在分享一件值得庆祝的事。"
    checks.append("只有当前对话里的短时印象，一次表达不等于长期习惯。")
    return "你在核对刚才提到的口味。" if op["origin"] else "听起来你在说自己的口味。"

"""Link an accepted judgment, not a quoted phrase, to nearby speech decisions."""

from dataclasses import dataclass
from time import monotonic

from .joint_session import available
from .neural_dialogue import restore
from .role_goal_plan import Speller
from .word_adjustment import FORMS, NAME, VARIANTS, VOICE, Adjustment
from .word_use_session import Proposal


@dataclass(frozen=True)
class Signal:
    code: str
    source: int
    recalled: bool = False
    closed: str = ""


def load(name=NAME):
    result = Adjustment.load(name)
    ck = restore(name)
    voice = Speller(VOICE, *ck["recall_dictionary"])
    voice.load_state_dict(ck["recall"])
    result.recall = voice.eval()
    return result


def observed(op, turn):
    if op.get("intent") == "receipt" and op.get("closed"):
        return Signal("other", turn, closed=op["closed"])
    if op.get("intent") != "adjustment":
        return None
    if op.get("retained"):
        return Signal(op["retained"], turn)
    if op.get("origin") and op["move"] in ("what_speed", "what_size", "mistaken"):
        return Signal(op["angle"], op["origin"], True)
    return None


def nearby(rows, turn, now):
    # The cast, day and clock bounds have already been checked by available().
    for row in reversed(rows):
        if (
            getattr(row, "regulation", None)
            and not row.regulation.recalled
            and not row.revoked
            and 0 <= turn - row.turn <= 6
            and 0 <= now - row.created < 160
        ):
            yield row.regulation


def focus(signals, axis):
    for s in signals:
        if s.closed == axis:
            return None
        if FORMS[s.code][0] == axis:
            return s
    return None


def recent(c, day, now):
    return tuple(nearby(available(c.live_flow, day, c.turn, c.active_role, now), c.turn, now))


def reverse(code):
    a, who, _, change, _ = FORMS[code]
    if who != "agent" or change not in ("up", "down"):
        return None
    goal = "down" if change == "up" else "up"
    return next(k for k, v in FORMS.items() if v == (a, who, "unknown", goal, "request"))


def propose(c, text, day, variant, now):
    model = c.system.adjustment
    signals = recent(c, day, now)
    rows = available(c.live_flow, day, c.turn, c.active_role, now)
    last = rows[-1] if rows and rows[-1].turn == c.turn else None
    active = getattr(last, "regulation", None)
    prior = None
    if active and not active.closed and not last.revoked and not getattr(c.live_flow, "sends", 0):
        # A read can point back to its source but may not renew the lifetime
        # of that source or turn it into a second independent observation.
        prior = next((s for s in signals if s.source == active.source and s.code == active.code), None)
    guess = model.reader.read(text, prior.code if prior else "other")
    if not guess:
        return
    label = guess.frame
    resolved = label
    retained = label
    source = None
    voice = model.voice
    if label in ("what_speed", "what_size"):
        source = focus(signals, FORMS[label][0])
        resolved = source.code if source else "other"
        retained = None
        if source:
            voice = model.recall
    elif guess.prior:
        if prior is None:
            return
        source = prior
        if label == "invert":
            resolved = reverse(prior.code)
            if not resolved:
                return
            retained = resolved
        elif label == "mistaken":
            resolved = prior.code
            voice = model.recall
            retained = None
        elif label == "positive":
            retained = None
    elif label in ("positive", "invert", "mistaken"):
        return
    style = "cat" if c.active_role == "cat" else "plain"
    variant = VARIANTS[variant % len(VARIANTS)]
    row = FORMS[resolved]
    line = voice.spell((*row, style, variant))
    if not line:
        return
    current = c.turn + 1
    role = c._origin("actor") if style == "cat" else None
    witness = source.source if source else None
    carried = c.turn if guess.prior and active and active.recalled else None
    refs = tuple(dict.fromkeys(t for t in (role, witness, carried, current) if t))
    return Proposal(
        line,
        refs,
        dict(
            event="word_use",
            intent="adjustment",
            move=label,
            angle=resolved,
            retained=retained,
            origin=witness or 0,
            role_condition=style,
            dimension=row[0],
            participant=row[1],
            observed=row[2],
            aim=row[3],
            attitude=row[4],
            confidence=round(guess.confidence, 6),
        ),
    )


def describe(op, checks):
    if op["move"] in ("what_speed", "what_size", "mistaken"):
        if not op["origin"]:
            return "在最近的对话里，我没找到你对这一点的反馈。"
        checks.append("只回查最近的反馈，没有把这次追问当成一条新要求。")
        return (
            "我在回看你对说话节奏的反馈。"
            if op["dimension"] == "speed"
            else "我在回看你对回复长短的反馈。"
        )
    if op["move"] == "positive":
        return "你是在澄清刚才那句话是夸奖。"
    if op["move"] == "invert":
        checks.append("沿用上一条反馈所指的属性，并反转调整方向。")
    who = op["participant"]
    if who in ("other", "peer"):
        subject = "你自己" if who == "peer" else "另一个人"
        return "你说的是" + subject + ("说得慢。" if op["observed"] == "low" else "说得快。")
    if op["attitude"] == "allow":
        return "你说不用赶时间。"
    if op["attitude"] == "reason":
        return "你在问我为什么回得慢。" if op["observed"] == "low" else "你在问我为什么回得快。"
    if op["attitude"] == "observe":
        return "你提到我回得快，暂时还不确定你想不想调整。"
    if op["attitude"] == "praise":
        return "你在夸我回复得快。" if op["dimension"] == "speed" else "你对这次的表达挺满意。"
    if op["attitude"] == "objection":
        if op["dimension"] == "speed":
            return "你嫌我回得慢，让你久等了。" if op["observed"] == "low" else "你觉得我说得太快了。"
        return "你觉得我讲得太少了。" if op["observed"] == "low" else "你觉得我说得太多了。"
    if op["dimension"] == "speed":
        return "你希望我快一点。" if op["aim"] == "up" else "你希望我放慢点。"
    return "你想听更详细的解释。" if op["aim"] == "up" else "你希望我简短一点。"


def preference(c, day, now=None):
    # No transcript, no profile setting. The most recent instruction on each
    # axis is considered, including a neutral one which cancels a prior choice.
    at = monotonic() if now is None else now
    rows = recent(c, day, at)
    options = []
    for axis in ("speed", "detail"):
        s = focus(rows, axis)
        if not s or not 0 <= c.turn - s.source < 4:
            continue
        _, who, _, goal, _ = FORMS[s.code]
        if who == "agent" and goal in ("up", "down"):
            options.append(s)
    if not options:
        return
    last = max(options, key=lambda s: s.source)
    # A request to speed up or slow down can be met by speaking in smaller
    # parts. It does not establish a preference for extra detail.
    scale, _, _, goal, _ = FORMS[last.code]
    return (1 if scale == "detail" and goal == "up" else -1), last.source


def realize(lines, setting, default):
    # All alternatives must have been emitted from one unchanged semantic
    # code. Never cut a sentence or drop an argument to meet a length limit.
    sign, turn = setting
    choices = [i for i, (s, done) in enumerate(lines) if s and done]
    if default not in choices or len(choices) < 2:
        return lines[default], None
    chosen = max(choices, key=lambda i: (sign * len(lines[i][0]), i == default))
    return lines[chosen], dict(
        source=turn,
        aim="expanded" if sign > 0 else "compact",
        candidates=len(choices),
        default=len(lines[default][0]),
        length=len(lines[chosen][0]),
    )


def tempo(rows, turn, role, now):
    # Perceived silence can influence the learned urge to speak. Physical
    # elapsed time, thought ticks, the send gate and the user's floor are intact.
    same = [r for r in rows if getattr(r, "role", None) == role]
    signal = focus(nearby(same, turn, now), "speed")
    if not signal or not 0 <= turn - signal.source < 4:
        return 1.0
    _, who, _, aim, _ = FORMS[signal.code]
    if who != "agent" or aim not in ("up", "down"):
        return 1.0
    gain = 1.0 if aim == "up" else -1.0
    age = next(now - r.created for r in reversed(same) if r.turn == signal.source)
    return 2.0 ** (gain * (1.0 - age / 160.0) * (1.0 - (turn - signal.source) / 4.0))


def regular(c, pending, info):
    """Score alternatives from the same generator in one batch, before sending."""
    import torch

    from .neural_dialogue import Conversation

    option = getattr(c, "delivery_option", None)
    if not option or not getattr(c.system, "adjustment", None) or c.floor_action != "pass":
        return Conversation._vocalize(c, *pending)
    style, role, mood, choice, entity, event = pending
    n = choice.shape[-1]

    def repeat(v):
        return v.expand(n, *v.shape[1:]) if v is not None else None

    original = int(choice.argmax())
    rows = c.model.decoder.generate(
        repeat(style),
        repeat(role),
        repeat(mood),
        torch.eye(n, device=choice.device, dtype=choice.dtype),
        repeat(entity),
        event=repeat(event),
    )
    result, metric = realize(rows, option, original)
    if metric:
        info["presentation"] = metric
    return result

"""Explicit preference statements and recall over the persisted session state."""
from __future__ import annotations

from dataclasses import dataclass, replace

from .preferences import preference, requested

OPEN = r"(?:什么|啥|哪些|哪类|哪种)"
QUERY_ALL = __import__("re").compile(
    r"^(?:你(?:还)?记得|你知道)?我(?:现在|目前|平时|一般|最|很|特别|也)?"
    r"(?:爱|喜欢|偏爱)(?:吃|喝|看|听|玩|做)?"
    r"(?:什么|啥|哪些|哪类|哪种)(?:东西|来着)?(?:吗|呢|呀)?[？?。]*$"
)


@dataclass(frozen=True)
class Reading:
    text: str
    sources: tuple
    details: dict
    state: object

    def report(self):
        return self.details


def _attitude(positive: bool, obj: str) -> str:
    return ("喜欢" if positive else "不喜欢") + obj


def _latest(entries, obj=None):
    result = []
    for item in reversed(entries):
        if obj is not None and item[0] != obj:
            continue
        if any(x[0] == item[0] for x in result):
            continue
        result.append(item)
    return result


def intended(text):
    word = text.strip()
    try:
        statement = preference(word)
    except Exception:
        statement = None
    if statement:
        return "record", statement[0], statement[1]
    if QUERY_ALL.fullmatch(word):
        return "all", None, None
    try:
        obj = requested(word)
    except Exception:
        obj = None
    if obj:
        return "one", obj, None
    return None


def propose(current, text, day, turn, variant=0):
    """Return a proposal only if the utterance is unambiguous about preference."""
    plan = intended(text)
    if plan is None or current is None:
        return None
    action, obj, positive = plan
    entries = tuple(getattr(current, "preferences", ()))
    v = variant % 4
    if action == "record":
        old = next((item for item in reversed(entries) if item[0] == obj), None)
        entries = (*entries, (obj, bool(positive), int(day), int(turn)))[-64:]
        state = replace(current, preferences=entries)
        phrase = _attitude(bool(positive), obj)
        if old is not None and old[1] != bool(positive):
            text_out = (
                f"我记得你以前说{_attitude(old[1], obj)}，现在改记成{phrase}了。"
            )
            refs = (old[3],)
        elif old is not None:
            options = (
                f"我记得，{phrase}。",
                f"这一点没忘，你喜欢{obj}。" if positive else f"这一点没忘，你不喜欢{obj}。",
                f"你又确认了一遍：你喜欢{obj}。" if positive else f"你又确认了一遍：你不喜欢{obj}。",
                f"嗯，{phrase}，我记着。",
            )
            text_out, refs = options[v], (old[3],)
        else:
            options = (
                f"记住了，你喜欢{obj}。" if positive else f"好，我记下你不喜欢{obj}。",
                f"嗯，我记着：你喜欢{obj}。" if positive else f"嗯，我记着：你不喜欢{obj}。",
                f"好，以后聊到这件事，我会记得你喜欢{obj}。" if positive else f"好，以后聊到这件事，我会记得你不喜欢{obj}。",
                f"明白了，你{phrase}。",
            )
            text_out, refs = options[v], (turn,)
        return Reading(
            text_out,
            tuple(refs),
            dict(
                event="preference", action="record", object=obj,
                value="like" if positive else "dislike", confidence=1.0,
                revised=bool(old is not None and old[1] != bool(positive)),
            ),
            state,
        )
    if action == "all":
        latest = [item for item in _latest(entries) if item[1]]
        if not latest:
            disliked = [item for item in _latest(entries) if not item[1]]
            if disliked:
                names = "、".join(item[0] for item in disliked[:4])
                options = (
                    f"你还没有说过喜欢什么；目前只说过你不喜欢{names}。",
                    f"我不知道你喜欢什么，只记得你不喜欢{names}。",
                    f"关于喜欢的东西还没有记录；你提过不喜欢{names}。",
                    f"你只告诉过我不喜欢{names}，还没说过喜欢什么。",
                )
                refs = tuple(item[3] for item in disliked[:4])
            else:
                names = ""
                options = (
                    "你还没有告诉过我喜欢什么。",
                    "我现在还不知道你的喜好，你愿意说一下吗？",
                    "关于你喜欢什么，我这边还没有可靠的记录。",
                    "这件事我暂时没记住，你可以直接告诉我。",
                )
                refs = ()
            return Reading(options[v], refs, dict(event="preference", action="missing", confidence=0.98),
                           current)
        names = "、".join(item[0] for item in latest[:4])
        options = (
            f"你之前说过，你喜欢{names}。",
            f"我记着的是你喜欢：{names}。",
            f"按你告诉我的，你喜欢{names}。",
            f"你之前提过喜欢{names}。",
        )
        refs = tuple(item[3] for item in latest[:4])
        return Reading(
            options[v], refs,
            dict(event="preference", action="recall", object=names, value="like", confidence=0.99),
            current,
        )
    latest = next((item for item in reversed(entries) if item[0] == obj), None)
    if latest is None:
        options = (
            f"你没有告诉过我喜欢还是不喜欢{obj}。",
            f"关于{obj}，我还没有可靠的喜好记录。",
            f"这件事我还不知道：你喜欢还是不喜欢{obj}？",
            f"{obj}？你没说过自己的偏好，我不想替你猜。",
        )
        return Reading(options[v], (), dict(event="preference", action="missing", object=obj, confidence=0.98),
                       current)
    phrase = _attitude(latest[1], obj)
    options = (
        f"你说过，{phrase}。",
        f"我记得你的说法是：{phrase}。",
        f"按你之前告诉我的，{phrase}。",
        f"你提过，{phrase}。",
    )
    return Reading(
        options[v], (latest[3],),
        dict(event="preference", action="recall", object=obj,
             value="like" if latest[1] else "dislike", confidence=0.99),
        current,
    )
